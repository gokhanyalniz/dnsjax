r"""Every MPI communicator the mesh uses is open before the solver runs.

``sharding._warm_communicators`` opens the mesh's MPI communicators as
the mesh is built, since XLA opens one only on the thread that
initialized MPI: a collective first over its group anywhere else dies
(``MPI: Communicator requested from a thread that is not the one MPI
was initialized from``) and the run hangs (the why: its docstring).

One four-rank launch (``mpirun -np 4``, a ``(2, 2)`` mesh, the MPI
collectives) runs the two patterns that can put a collective off that
thread, on the solver mesh, where each must work:

- **in-program maxima**: ``solvers._factor_checked`` with the
  cross-device maxima of its measures taken in the same program;
- **pending input**: a program compiled ahead and dispatched while its
  input is still being copied, for each kind of collective the solver
  issues -- an ``all_to_all`` and a ``ppermute`` along each axis, a
  ``psum`` over the whole mesh.

As controls, the same two patterns run over the mesh's diagonal pairs,
a device group the solver never uses and so nothing opened: each must
be refused, or the cases above prove nothing.  Which thread a rank's
collective lands on is the runtime's choice, so one refusal is enough:
a rank whose collective stayed on the launching thread waits in it for
its refused peer.  Each control therefore has a launch of its own,
which the first rank refused ends by leaving with an error.

A further launch puts the odd ranks on a simulated second host
(``_fake_host.py``).  The mesh then groups each node's devices, so the
id-ordered group ``jax.experimental.multihost_utils`` gathers over --
the wall-clock stop's ``any_process``, the snapshot barrier, the
closing memory line -- is another communicator (the
:mod:`dnsjax.sharding` Design notes, "Warming the MPI communicators").
There a pending ``psum`` over that group must work, and
``any_process`` agree on every rank; a pending ``psum`` over the
reversed order, which nothing opens, is the control (each on one row
of the block: ``psum_w``).  Where the namespaces cannot be made the
launch is skipped with a notice.

A launch of cases must also exit 0, the guard of the communicators
kept alive at exit (the same Design notes, "Keeping the communicators
alive at exit").

Needs ``mpirun``, coreutils ``timeout`` and the MPIwrapper library the
MPI collectives load (``docs/cpu-collectives.md``); without the
library the run would be on gloo, so the script skips.  Run as a
script::

    uv run python tests/test_mpi_communicators.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _fake_host  # noqa: E402
from _live import report, run_live  # noqa: E402

_RANKS = 4
_TIMEOUT = 300
_REFUSAL = "Communicator requested from a thread"

#: Rows of each rank's copied block: 2048 x 2048 float64 is 32 MiB, a
#: copy of milliseconds, against the microseconds between starting it
#: and dispatching the program that reads it.
_ROWS = 2048

_CASES = (
    "in-program maxima",
    "pending all_to_all np0",
    "pending all_to_all np1",
    "pending ppermute np0",
    "pending ppermute np1",
    "pending psum mesh",
)
_CONTROLS = ("control in-program maxima", "control pending psum")
_HOST_CASES = (
    "two hosts: the mesh's order is not the ids'",
    "two hosts: pending psum, id order",
    "two hosts: any_process",
)
_HOST_CONTROLS = ("two hosts: control pending psum, reversed order",)


#: What one launch runs: a set of cases, or a single control.
_MESH, _HOSTS = "mesh", "hosts"


def _child(part: str) -> None:
    """One rank: build the mesh as the solver does, run *part*.

    *part* is :data:`_MESH` or :data:`_HOSTS`, the cases on the solver
    mesh without or with the simulated second host, or the name of one
    control.
    """
    from dnsjax.parameters import padded_res, params

    params.phys.system = "plane-couette"
    params.res.nx, params.res.ny, params.res.nz = 8, 33, 8
    params.dist.np0 = params.dist.np1 = 2
    padded_res.set_padded_resolution(params)
    from dnsjax.bootstrap import configure_jax_runtime

    configure_jax_runtime()
    import jax
    import numpy as np
    from jax import numpy as jnp
    from jax.sharding import AxisType, Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from dnsjax.sharding import sharding
    from dnsjax.solvers import _factor_checked

    rank = jax.process_index()

    def emit(case: str, status: str, detail: str = "") -> None:
        print(f"RESULT {rank} {case} | {status} | {detail}", flush=True)

    if jax.config.jax_cpu_collectives_implementation != "mpi":
        for case in {_MESH: _CASES, _HOSTS: _HOST_CASES}.get(part, (part,)):
            emit(case, "skipped", "the run is not on the MPI collectives")
        return

    def attempt(case: str, run) -> None:
        try:
            note = run()
        except Exception as exc:  # noqa: BLE001 -- reported to the parent
            text = " ".join(str(exc).split())
            status = "refused" if _REFUSAL in text else "error"
            emit(case, status, text[:160])
            if status == "refused" and case == part:
                # mpirun then ends the ranks waiting for this one.
                os._exit(1)
            return
        emit(case, "ok", note or "")

    def band_on(mesh: Mesh, spec: P) -> jax.Array:
        # Diagonally dominant, so the no-pivot LU is well posed, and zero
        # in the slots outside the matrix, as every band is.
        band = np.random.default_rng(0).uniform(-1, 1, (4, 4, 64, 5))
        band[..., 2] += 10.0
        for i, first in enumerate((2, 1)):
            band[..., i, :first] = band[..., -1 - i, 5 - first :] = 0.0
        return sharding.distribute(band, NamedSharding(mesh, spec))

    @jax.jit
    def maxima(a_band: jax.Array) -> tuple[jax.Array, jax.Array]:
        # Two bands, as in a group of operators: independent of each
        # other, so the runtime spreads them over its threads.
        measures = [_factor_checked(a)[2:] for a in (a_band, 2.0 * a_band)]
        resid, max_u, max_a = (
            jnp.maximum(*(jnp.max(m) for m in pair))
            for pair in zip(*measures, strict=True)
        )
        return resid, max_u / max_a

    def in_program(a_band: jax.Array):
        def run() -> str:
            resid, growth = maxima(a_band)
            return f"resid {float(resid):.1e} growth {float(growth):.2f}"

        return run

    def pending(mesh: Mesh, body):
        """Run *body*, compiled ahead, on an input still being copied.

        A 1-D mesh gets a second, unsharded axis on its data, so that
        every device's block is the same ``(_ROWS, _ROWS)`` either way.
        """
        names = mesh.axis_names
        spec = P(*names) if len(names) == 2 else P(names[0], None)
        blocks = mesh.devices.shape if len(names) == 2 else (mesh.size, 1)
        shape = tuple(_ROWS * n for n in blocks)
        x = jax.make_array_from_callback(
            shape,
            NamedSharding(mesh, spec),
            lambda index: np.ones((_ROWS, _ROWS)),
        )
        program = (
            jax.jit(
                jax.shard_map(body, mesh=mesh, in_specs=spec, out_specs=spec)
            )
            .lower(x)
            .compile()
        )

        def run() -> str:
            local = x.addressable_shards[0].data
            copy = jax.device_put(
                local, next(iter(local.devices())), may_alias=False
            )
            busy = not copy.is_ready()
            out = program(
                jax.make_array_from_single_device_arrays(
                    shape, x.sharding, [copy]
                )
            )
            out.block_until_ready()
            if not busy:
                raise RuntimeError("the input was ready at dispatch")
            return ""

        return run

    def a2a(axis: str):
        return lambda b: jax.lax.all_to_all(b, axis, 0, 0, tiled=True)

    def ppermute(axis: str):
        return lambda b: jax.lax.ppermute(b, axis, [(0, 1), (1, 0)])

    def one_d(devices: list) -> Mesh:
        return Mesh(np.array(devices), ("w",), axis_types=(AxisType.Explicit,))

    def psum_w(b):
        # One row of the block: a message of 32 MiB stalls between the
        # simulated hosts (Open MPI's shared memory has no single-copy path
        # across user namespaces), and the copy alone keeps the input
        # pending.
        return jax.lax.psum(b[:1], "w")

    if part in _HOST_CONTROLS:
        reversed_ = one_d(jax.devices()[::-1])
        jax.set_mesh(reversed_)
        attempt(part, pending(reversed_, psum_w))
        jax.set_mesh(sharding.mesh)
        return

    if part == _HOSTS:
        ids = [d.id for d in jax.devices()]
        order = [d.id for d in sharding.mesh.devices.flat]
        if order != ids:
            emit(_HOST_CASES[0], "ok", f"mesh {order}, ids {ids}")
        else:
            emit(_HOST_CASES[0], "error", f"both {ids}: no second host")
        # The group multihost_utils gathers over: every device, in id
        # order (one per process).
        by_id = one_d(jax.devices())
        jax.set_mesh(by_id)
        attempt(_HOST_CASES[1], pending(by_id, psum_w))
        jax.set_mesh(sharding.mesh)

        def agree() -> str:
            some, none = (
                sharding.any_process(rank == 1),
                sharding.any_process(False),
            )
            if (some, none) != (True, False):
                raise RuntimeError(f"any_process gave {some}, {none}")
            return ""

        attempt(_HOST_CASES[2], agree)
        return

    mesh = sharding.mesh
    if part in _CONTROLS:
        # Axis "b" pairs the solver grid's diagonals, which are neither
        # an np0 group nor an np1 group.
        grid = mesh.devices
        diagonal = Mesh(
            np.array([[grid[0, 0], grid[1, 1]], [grid[0, 1], grid[1, 0]]]),
            ("a", "b"),
            axis_types=(AxisType.Explicit, AxisType.Explicit),
        )
        jax.set_mesh(diagonal)
        run = (
            in_program(band_on(diagonal, P("b", None, None, None)))
            if part == _CONTROLS[0]
            else pending(diagonal, lambda b: jax.lax.psum(b, "b"))
        )
        attempt(part, run)
        jax.set_mesh(mesh)
        return

    attempt(
        "in-program maxima",
        in_program(band_on(mesh, P("np0", "np1", None, None))),
    )
    attempt("pending all_to_all np0", pending(mesh, a2a("np0")))
    attempt("pending all_to_all np1", pending(mesh, a2a("np1")))
    attempt("pending ppermute np0", pending(mesh, ppermute("np0")))
    attempt("pending ppermute np1", pending(mesh, ppermute("np1")))
    attempt(
        "pending psum mesh",
        pending(mesh, lambda b: jax.lax.psum(b, ("np0", "np1"))),
    )


def _mpi_wrapper_found() -> bool:
    from dnsjax.bootstrap import _mpiwrapper_lib

    return _mpiwrapper_lib() is not None


def _verdicts(stdout: str) -> dict[str, list[tuple[str, str]]]:
    """Each case's ``(status, detail)`` per rank, from the RESULT lines.

    Split on the ``RESULT <rank>`` token rather than on line ends:
    ``mpirun`` merges the ranks' streams, and one rank's line can land
    in the middle of another's.
    """
    seen: dict[str, list[tuple[str, str]]] = {}
    for record in re.split(r"(?=RESULT \d+ )", stdout):
        if not record.startswith("RESULT "):
            continue
        line = record.splitlines()[0]
        if line.count("|") < 2:
            continue  # cut short by the end of a control's launch
        head, status, detail = (p.strip() for p in line.split("|", 2))
        case = head.split(" ", 2)[2]
        seen.setdefault(case, []).append((status, detail))
    return seen


def _judge(
    res: subprocess.CompletedProcess, cases: tuple[str, ...]
) -> tuple[int, list[tuple[str, str]]]:
    """``(passed, failures)`` of one launch of *cases*.

    Every rank must report every case ``ok``, and the launch exit 0.
    """
    seen = _verdicts(res.stdout)
    passed = 0
    failures: list[tuple[str, str]] = []
    for case in cases:
        got = seen.get(case, [])
        statuses = {status for status, _ in got}
        if statuses == {"skipped"}:
            print(f"  SKIP  {case}: {got[0][1]}")
            continue
        if len(got) == _RANKS and statuses == {"ok"}:
            print(f"  PASS  {case}")
            passed += 1
            continue
        if len(got) < _RANKS:
            reason = (
                f"{len(got)} of {_RANKS} ranks reported (exit "
                f"{res.returncode}; 124 is a hang)"
            )
        else:
            bad = next(d for s, d in got if s != "ok")
            reason = f"{sorted(statuses)}: {bad}"
        print(f"  FAIL  {case}: {reason}")
        failures.append((case, reason))
    if not failures and res.returncode != 0:
        failures.append(("launch", f"exit {res.returncode}"))
    return passed, failures


def _judge_control(
    res: subprocess.CompletedProcess, case: str
) -> tuple[int, list[tuple[str, str]]]:
    """``(passed, failures)`` of one control's launch: a rank refused."""
    got = _verdicts(res.stdout).get(case, [])
    statuses = {status for status, _ in got}
    if statuses == {"skipped"}:
        print(f"  SKIP  {case}: {got[0][1]}")
        return 0, []
    if "refused" in statuses:
        print(f"  PASS  {case}")
        return 1, []
    if statuses == {"ok"}:
        reason = (
            "ran on the launching thread on every rank that reported, so "
            "the cases above prove nothing: the test can no longer detect "
            "the failure"
        )
    else:
        reason = (
            f"no rank refused: {got or 'none reported'} (exit "
            f"{res.returncode}; 124 is a hang)"
        )
    print(f"  FAIL  {case}: {reason}")
    return 0, [(case, reason)]


def main() -> int:
    if "--child" in sys.argv:
        _child(sys.argv[sys.argv.index("--child") + 1])
        return 0
    if shutil.which("mpirun") is None or shutil.which("timeout") is None:
        print("mpirun and coreutils timeout are needed")
        return 1
    if not _mpi_wrapper_found():
        print("  SKIP  no MPIwrapper library: the run would be on gloo")
        return 0

    # The MPI collectives are the point, so nothing may pick gloo, and
    # the forced host-device count of the in-process tests must not
    # reach a production launch.
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("XLA_FLAGS", "JAX_CPU_COLLECTIVES_IMPLEMENTATION")
    }
    env["NO_COLOR"] = "1"
    # coreutils ``timeout`` ends a hung run with SIGTERM, which mpirun
    # passes on to its ranks; ``-k`` kills one that ignores it.
    launch = [
        "timeout",
        "-k",
        "10",
        str(_TIMEOUT),
        "mpirun",
        "--oversubscribe",
    ]
    launch += ["-np", str(_RANKS)]

    passed = 0
    failures: list[tuple[str, str]] = []

    def run(part: str, env: dict[str, str], wrap=lambda child: child) -> None:
        """Launch *part* and add its verdicts."""
        nonlocal passed
        try:
            res = run_live(
                [*launch, *wrap([sys.executable, __file__, "--child", part])],
                env=env,
                timeout=_TIMEOUT + 60,
            )
        except subprocess.TimeoutExpired:
            failures.append((part, "outlived its backstop"))
            return
        cases = {_MESH: _CASES, _HOSTS: _HOST_CASES}.get(part)
        more, also = _judge(res, cases) if cases else _judge_control(res, part)
        passed += more
        failures.extend(also)

    for part in (_MESH, *_CONTROLS):
        run(part, env)

    with tempfile.TemporaryDirectory(prefix="mpi_communicators_") as tmp:
        boot_id = _fake_host.write_boot_id(Path(tmp))
        why = _fake_host.unavailable(boot_id)
        if why is not None:
            print(f"  SKIP  two hosts: {why}")
            return report(passed, failures)
        two_env = {
            **env,
            "DNSJAX_TEST_SECOND_HOST": "rank % 2",
            "DNSJAX_TEST_BOOT_ID": str(boot_id),
        }
        for part in (_HOSTS, *_HOST_CONTROLS):
            run(part, two_env, _fake_host.wrap)
    return report(passed, failures)


if __name__ == "__main__":
    sys.exit(main())
