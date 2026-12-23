r"""Integration tests for the twin-run driver (``dnsjax-twin``).

All cases launch the real driver via ``mpirun`` (the solver launch
contract; the whole script skips when ``mpirun`` is absent) against a
tiny plane-Couette MFU parent snapshot built in-process at module
scope, in temporary member directories:

1. Fresh start: ``twin.json`` records the member (seed / e0 / parent
   clock, and the seed's spectral peak against a supplied
   ``twin.re_tau``, which at the default ``twin.smoothness`` and a
   far-off `$Re_\tau$` prints the off-target note; an explicit
   smoothness without ``twin.re_tau`` records no wall-unit peak and
   prints none, checked in item 2's launch), ``twin.dat`` has the
   sorted column set, a uniform time
   grid from the inherited parent clock and first-row ``E_d == e0`` to
   the float cancellation floor, ``stats.dat`` / ``stats_twin.dat``
   share one column set and sample times (the partner's ``E'``
   differing), the IC + final snapshot *pairs* match in
   ``(t, it)``, and ``probes.json`` names the reference state and the
   member's ``parent_it``, from which ``probes.bin``'s cadence counts.
2. Off-phase parent: a member harvested from a snapshot whose ``it``
   is not a multiple of the sample cadence still records on its own
   uniform relative grid -- the four streams whose gates are separate,
   from one launch.
3. ``twin.e0 = 0``: the partner is an exact copy stepped by the same
   jitted stepper, so every ``E_d`` row is exactly zero and, with the
   three per-state streams on, each ``*_twin.dat`` is byte-identical
   to its reference counterpart -- the determinism guard for the
   whole lockstep loop.
4. Paired restart: run to ``T1``, resume from the final pair to
   ``T2``; the concatenated ``twin.dat``, ``stats.dat`` and
   ``stats_twin.dat`` match an uninterrupted run to ``T2``
   row-for-row **exactly** (iterative-CN is stateless across steps,
   snapshots round-trip bit-exactly, single-device CPU stepping is
   deterministic), with one duplicated seam sample equal to the row it
   duplicates; the resume never re-perturbs.
5. ``mpirun -np 2 --dist.np1 2``: the multi-process path produces the
   same (device-count-independent) initial ``E_d`` and, with the
   spectra, cube and reduced-snapshot outputs on, gathers whole
   records: the ``(y, k)`` spectra integrate, and the ``(k_z, k_x)``
   spectra sum, to ``twin.dat``'s ``E_d`` (rtol 1e-10), the energy
   cubes to the `$y$`-folded marginals, and every reduced difference
   snapshot carries a finite pressure.
6. Non-finite guard: a deliberately exploding configuration exits
   with code 3 and one ``FATAL: non-finite`` line.
7. Spectra stream: per-record ``e_delta`` sums equal ``twin.dat``'s
   ``E_d`` through the binary round trip, and the decorrelation ratio
   is finite wherever ``e_ref > 0``; a paired restart appends on a
   uniform grid (seam duplicate dropped by the reader); a sidecar-less
   ``.bin`` is refused; the final pair, addressed through
   ``partner_of``, feeds ``integral_lengths`` (finite, positive,
   domain-bounded), which refuses a pair from two different writes.
8. Budget closure: `$dE_X/dt = P_X + T_X - \epsilon_X$` per
   component on a real run, as a **structural** guard -- term counts,
   ``*_tot`` sum-consistency, sample count, and order-of-magnitude
   bounds that a missing term would still break.  The convergence
   claim lives in ``lab/tests/test_twin_budget.py``, on three-rung
   ladders across both Cartesian flows and every driving mode; why,
   with the six-run seed sweep behind that split:
   ``test_budget_closure``'s docstring.  ``--only closure`` (any
   test-name fragment) runs a subset; ``--seed N`` varies the
   partner's seed, as that sweep did.  ``--mean-free`` overrides
   ``twin.mean_flow`` off, so the partner carries no ``(0, 0)``
   content: it isolates the partner's mean-mode content from
   everything else (the parent is unaffected either way,
   ``_build_parents`` taking the generator's mean-free default).  The
   sweep shows the residual's seed-to-seed spread exceeding the
   refinement effect with and without it.
9. Every driver-level guard fires on a real input: missing
   ``twin.e0``, a snapshot recording a ``[force]`` section, one of the
   other precision, the three
   bad start-mode quadrants (partner without ``twin.json``,
   ``twin.json`` without partner, a stale ``twin.dat``,
   ``stats_twin.dat`` or ``.bin`` sidecar), an odd ``res.nz`` with or
   without a ``(y, k)`` stream, a ``twin.json`` mismatch on resume, a
   trajectory-defining change on resume, an inconsistent
   ``(t, it)`` snapshot pair, and cubes on a wall-normal grid they
   cannot fold, refused before anything is written.  A run killed
   between the two writes of a pair leaves no partner of an earlier
   run beside the new reference.
10. The corrector-convergence check judges every step since the
    previous host sync, for both states: the closing ``err =``
    against their first corrector-stream rows.
11. The 3-D cubes and the reduced snapshots: one tar per sample at
    every on-grid relative step, the final one included; the reduced
    difference field is the host reduction of the full pair's
    difference; nothing is written for the partner; a paired restart
    carries every directory on; and at ``twin.e0 = 0`` every
    difference cube, ``Delta u`` and ``Delta p`` is exactly zero.
12. The reference spectra split: by default the reference streams
    sample exactly the difference streams' times and the merged reads
    equal the split ones; another reference cadence leaves ``nan``
    rows in the merged read; and a member recorded in the pre-split
    layout (made by rewriting a run's streams on disk) resumes in it,
    combined, with no reference stream.
13. The wall-normal-resolved streams (``twin_yspectra.bin``,
    ``twin_ybudget.bin``) through a paired restart, with the identities
    that make them a strict refinement of the old diagnostics: both
    marginals integrate to ``twin.dat``'s ``E_d`` and give back every
    ``twin.bins`` column, the three bins partition ``E_d``, and the
    convective budget's `$k$`-sums reproduce ``twin_budget.dat``'s
    ``P_tot`` / ``eps_tot`` (rtol 1e-9 to 1e-12).  Each static flag
    runs a member of its own: ``twin.x0_planes`` off (no plane; the
    ``(0, 0)`` mode and the bins as with it) and ``twin.spectra_ref =
    False`` (no reference half).  A sidecar-less ``.bin`` is refused.
14. Each member of a pair is the run that ``dnsjax`` makes from its
    first snapshot, bit for bit, under ``cnab2`` and with a held mean
    velocity: the per-state streams and the final state of both, and
    the reference's probes and reduced snapshots.  A sample cadence that
    does not divide the number of steps takes no sample at the end.

Usage::

    uv run python lab/tests/test_twin_driver.py
    uv run python lab/tests/test_twin_driver.py --only budget --mean-free
    uv run python lab/tests/test_twin_driver.py --only budget --seed 5
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

# Single-device in-process setup: only used to *build* the parent
# snapshots the driver subprocesses start from.  The singletons are
# captured per process, so a parent at a different resolution (the
# closure self-convergence pair) is built by re-invoking this script
# as a worker: ``--build-parent NX NY NZ OUT``.
from dnsjax.bootstrap import (  # noqa: E402
    configure_jax_platform,
    platform_from_argv,
)
from dnsjax.parameters import (  # noqa: E402
    Parameters,
    padded_res,
    params,
    update_parameters,
)

#: Control switch (module docstring, item 8): force the partner's
#: perturbation mean-free, the pre-``init.random_mean_flow`` behaviour.
#: Read here rather than in ``main`` because ``_twin_args`` is module
#: level; it never reaches the ``--build-parent`` worker, rightly: the
#: parent does not depend on it.
MEAN_FREE = "--mean-free" in sys.argv

#: ``--seed N`` overrides ``_twin_args``' default partner seed, so the
#: closure bounds below can be re-measured across seeds without editing
#: the file; read here for the same reason as ``MEAN_FREE``.
SEED = 3
if "--seed" in sys.argv:
    SEED = int(sys.argv[sys.argv.index("--seed") + 1])

if "--build-parent" in sys.argv:
    _i = sys.argv.index("--build-parent")
    _NX, _NY, _NZ = (int(v) for v in sys.argv[_i + 1 : _i + 4])
    _OUT = Path(sys.argv[_i + 4])
else:
    _NX, _NY, _NZ = 8, 17, 8
    _OUT = None

update_parameters(
    Parameters(
        phys={"system": "plane-couette", "re": 400.0},
        geo={"lx": 5.497787143782138, "lz": 3.7699111843077517},
        res={
            "nx": _NX,
            "ny": _NY,
            "nz": _NZ,
            "fd_order": 4,
            "double_precision": True,
        },
    )
)
padded_res.set_padded_resolution(params)
configure_jax_platform(platform_from_argv())

import _repo  # noqa: E402, F401 -- the core suite's helpers
import numpy as np  # noqa: E402
from _live import run_live  # noqa: E402
from dnsjax_lab.analysis.twin.series import (  # noqa: E402
    ClosureResiduals,
    closure_residuals,
    read_dat,
    read_twin,
)
from dnsjax_lab.extensions import force_params  # noqa: E402
from numpy.testing import (  # noqa: E402
    assert_allclose,
    assert_array_equal,
)

from dnsjax.extensions import reset_extensions  # noqa: E402
from dnsjax.snapshot_meta import read_snapshot_meta  # noqa: E402

PARENT_T = 1.0
PARENT_IT = 100
DT = params.step.dt
E0 = 1e-6

_SESSION = Path(tempfile.mkdtemp(prefix="twin_driver_"))
PARENT = _SESSION / "parent.tar"
PARENT_FORCED = _SESSION / "parent_forced.tar"
#: The same state three steps on the clock, so its ``it`` is *not* a
#: multiple of the cadences the tests use.  Everything else here
#: harvests a parent at ``PARENT_IT = 100``, which every cadence
#: divides, and a run from such a parent cannot tell member-counted
#: cadences from absolute ones (:func:`test_offphase_parent_grid`).
PARENT_OFFPHASE = _SESSION / "parent_offphase.tar"
OFFPHASE_STEPS = 3

#: The ``twin.dat`` columns without ``twin.bins`` (the default) and with
#: it: ``t``, then the sorted keys of the ``twin_energies`` dict (a
#: jitted dict comes back in sorted key order), so a column added there
#: shows up here first.
TWIN_COLS = ["t", "E_d", "E_ref"]
TWIN_COLS_BINNED = [
    "t",
    "E_d",
    "E_dU",
    "E_du1",
    "E_du1_x",
    "E_du1_y",
    "E_du1_z",
    "E_du2",
    "E_ref",
]


def _build_parents() -> None:
    """Parent snapshots: a plain one and one recording ``[force]``."""
    from dnsjax.ic.random_field import generate_random_state
    from dnsjax.snapshot import save_snapshot

    state = generate_random_state(0.1, 0.4, 0.4, 0.14, 1)
    if _OUT is not None:  # --build-parent worker invocation
        save_snapshot(state, PARENT_T, PARENT_IT, _OUT, isnap=0)
        return
    save_snapshot(state, PARENT_T, PARENT_IT, PARENT, isnap=0)
    save_snapshot(
        state,
        PARENT_T + OFFPHASE_STEPS * DT,
        PARENT_IT + OFFPHASE_STEPS,
        PARENT_OFFPHASE,
        isnap=0,
    )

    # A snapshot whose embedded params carry a configured [force]
    # section (set directly on the singleton -- the recorded dump
    # reads it): resuming it must trip the driver's force guard.
    force_params.modes = "1,0"
    force_params.profiles = "unused.npz"
    force_params.amplitude = 0.1
    force_params.it_force = 1
    save_snapshot(state, PARENT_T, PARENT_IT, PARENT_FORCED, isnap=0)
    reset_extensions()


def _run_twin(
    workdir: str | Path,
    args: list[str],
    np_count: int = 1,
    np1: int = 1,
    expect: int = 0,
    module: str = "dnsjax_lab.twin",
):
    """Launch ``mpirun -np N python -m`` *module* in *workdir*.

    A *module* ending in ``.py`` is a script, run by its path.
    """
    cmd = [
        "mpirun",
        "-np",
        str(np_count),
        sys.executable,
        *([module] if module.endswith(".py") else ["-m", module]),
        "--dist.platform",
        "cpu",
        "--dist.np0",
        "1",
        "--dist.np1",
        str(np1),
        "--stop.check_laminarization",
        "False",
        "--outs.stats_precision",
        "17",
        *args,
    ]
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    result = run_live(cmd, cwd=workdir, env=env)
    if result.returncode != expect:
        raise AssertionError(
            f"{module} exited {result.returncode}, expected {expect}:\n"
            + "\n".join(result.stdout.splitlines()[-15:])
            + "\n"
            + "\n".join(result.stderr.splitlines()[-15:])
        )
    return result


def _twin_args(
    t_end: float,
    seed: int = SEED,
    e0: float = E0,
    t_start: float = PARENT_T,
    smoothness: float | None = 0.4,
) -> list[str]:
    """Driver arguments running from *t_start* to *t_end*.

    ``stop.max_sim_time`` is the horizon relative to the run's own
    initial condition, so a resume passes the resumed pair's clock as
    *t_start* (``t_start + (t_end - t_start)`` is exact in binary
    floating point for these values, so the stop time -- and with it
    the sample count every stream assertion below counts -- is the
    same whichever launch produced it).

    *smoothness* pins ``twin.smoothness`` at the value every bound in
    this file was measured with; ``None`` leaves the driver's own
    default, which is tuned for a production box rather than this one
    (:class:`dnsjax_lab.twin.driver.TwinParams`).
    """
    args = [
        "--init.snapshot",
        str(PARENT),
        "--twin.e0",
        repr(e0),
        "--twin.seed",
        str(seed),
        "--stop.max_sim_time",
        repr(t_end - t_start),
    ]
    if smoothness is not None:
        args += ["--twin.smoothness", repr(smoothness)]
    if MEAN_FREE:
        # ``twin.mean_flow`` defaults on; this is its only override.
        args += ["--twin.mean_flow", "False"]
    return args


def _expect_error(result, fragment: str) -> None:
    output = result.stdout + result.stderr
    assert fragment in output, (
        f"expected {fragment!r} in the driver output; tail:\n"
        + "\n".join(output.splitlines()[-15:])
    )


# ── Fresh start ──────────────────────────────────────────────────────


def test_fresh_start_e0_exact() -> None:
    # The one launch at the driver's own ``twin.smoothness`` default:
    # everything asserted here holds for any perturbation shape.  The
    # supplied Re_tau is far from the default's, so the off-target note
    # must appear.
    re_tau = 20.0
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_twin(
            tmp,
            [
                *_twin_args(1.1, smoothness=None),
                "--outs.it_stats",
                "5",
                "--twin.re_tau",
                repr(re_tau),
                # A probe cadence that PARENT_IT is not a multiple of,
                # so a grid counted from it = 0 would show.
                "--probes.modes",
                "0,1",
                "--probes.it_probes",
                "3",
            ],
        )
        tmp = Path(tmp)

        meta = json.loads((tmp / "twin.json").read_text())
        assert meta["seed"] == 3 and meta["e0"] == E0
        assert meta["parent_t"] == PARENT_T
        assert meta["parent_it"] == PARENT_IT
        # lambda* = 4 pi |ln(1 - s)| h (``dnsjax.ic.random_field``).
        peak = 4.0 * np.pi * abs(np.log1p(-meta["smoothness"]))
        assert meta["re_tau"] == re_tau
        assert_allclose(meta["seed_peak_lambda"], peak, rtol=1e-15)
        assert_allclose(
            meta["seed_peak_lambda_plus"], peak * re_tau, rtol=1e-15
        )
        _expect_error(result, "note: the twin.smoothness default")

        # The probe stream is the reference's, its cadence counted from
        # the perturbation step, and its sidecar says both.
        from dnsjax_lab.analysis.response.probes import read_probes

        probes = read_probes(tmp)
        assert probes.meta["state"] == "reference", probes.meta
        assert probes.meta["parent_it"] == PARENT_IT, probes.meta
        steps = np.rint((probes.t - PARENT_T) / DT).astype(int)
        assert_allclose(probes.t, PARENT_T + steps * DT, rtol=0, atol=1e-12)
        assert steps[0] == 0 and (steps % 3 == 0).all(), steps

        cols = read_dat(tmp / "twin.dat")
        assert list(cols) == TWIN_COLS
        n = round(0.1 / DT)
        assert cols["t"].shape[0] == n + 1
        assert_allclose(
            cols["t"], PARENT_T + np.arange(n + 1) * DT, rtol=0, atol=1e-12
        )
        # E_d(t0) == e0 up to the (state1 + delta) - state1
        # cancellation floor.
        assert_allclose(cols["E_d"][0], E0, rtol=1e-10)

        # The per-state statistics pair: same columns, same sample
        # times, one file per state (the partner under ``_twin``).
        ref_stats = read_dat(tmp / "stats.dat")
        twin_stats = read_dat(tmp / "stats_twin.dat")
        assert list(ref_stats) == list(twin_stats), (
            f"{list(ref_stats)} != {list(twin_stats)}"
        )
        assert "E'" in ref_stats, list(ref_stats)
        # A t0 row, one per in-loop cadence hit (``it > it0``), and a
        # final row.  The loop runs it = PARENT_IT .. PARENT_IT + n - 1.
        n_stats = (
            sum(1 for i in range(PARENT_IT + 1, PARENT_IT + n) if i % 5 == 0)
            + 2
        )
        for name, cols_ in (("stats", ref_stats), ("stats_twin", twin_stats)):
            assert cols_["t"].shape[0] == n_stats, (
                f"{name}.dat has {cols_['t'].shape[0]} rows, not {n_stats}"
            )
        assert_allclose(
            twin_stats["t"],
            ref_stats["t"],
            rtol=0,
            atol=0,
            err_msg="the two stats streams sample different times",
        )
        # A real perturbation: the partner is a different state.
        assert (twin_stats["E'"] != ref_stats["E'"]).any()

        # IC and final snapshot pairs, each internally consistent.
        for stem in ("state00000", "state00001"):
            ref = read_snapshot_meta(tmp / f"{stem}.tar")
            twin = read_snapshot_meta(tmp / f"{stem}_twin.tar")
            assert ref["t"] == twin["t"] and ref["it"] == twin["it"]
        assert read_snapshot_meta(tmp / "state00001.tar")["it"] == (
            PARENT_IT + n
        )
    print("fresh start (e0 exactness, grids, pairs): OK")


def test_offphase_parent_grid() -> None:
    r"""A member's sample grid is its own, not its parent's ``it``.

    Every cadence is counted from the member's perturbation step
    (``dnsjax_lab.twin.driver``, "Sample-cadence anchor", which says
    what that buys an ensemble), so a member harvested from a snapshot
    whose ``it`` is not a multiple of the cadence still samples at
    `$t_\mathrm{parent} + n\,c\,\Delta t$`.  Gated on the absolute
    counter instead, this parent's stream would sit at
    `$0, 2\Delta t, 7\Delta t, 10\Delta t$`, sharing nothing but
    `$t = 0$` with a member harvested three steps away.

    One launch, each stream family gated separately: the ``.dat`` pair
    (``[outs]`` cadence), ``twin.dat`` (``[twin]``) and a binary
    ``(y, k)`` stream.
    """
    cadence, n = 5, 10
    t0 = PARENT_T + OFFPHASE_STEPS * DT
    args = list(_twin_args(t0 + n * DT, t_start=t0))
    args[1] = str(PARENT_OFFPHASE)
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_twin(
            tmp,
            [
                *args,
                "--outs.it_stats",
                str(cadence),
                "--twin.it_energy",
                str(cadence),
                "--twin.it_yspectra",
                str(cadence),
            ],
        )
        # An explicit smoothness and no twin.re_tau: the peak has no
        # wall-unit value and draws no note (the fresh-start test's
        # counterpart).
        assert "note: the twin.smoothness default" not in result.stdout
        from dnsjax_lab.analysis.twin import read_twin_yspectra

        assert (PARENT_IT + OFFPHASE_STEPS) % cadence != 0, (
            "the parent is on the cadence grid; this test proves nothing"
        )
        # t0, the one in-loop cadence hit, and the final row/record.
        want = t0 + np.arange(0, n + 1, cadence) * DT
        streams = {
            "twin.dat": read_dat(Path(tmp) / "twin.dat")["t"],
            "stats.dat": read_dat(Path(tmp) / "stats.dat")["t"],
            "stats_twin.dat": read_dat(Path(tmp) / "stats_twin.dat")["t"],
            "twin_yspectra.bin": read_twin_yspectra(tmp).t,
        }
        for name, got in streams.items():
            assert_allclose(
                got,
                want,
                rtol=0,
                atol=1e-12,
                err_msg=f"{name} does not sample the member's own grid",
            )
        meta = json.loads((Path(tmp) / "twin.json").read_text())
        assert meta["re_tau"] is None
        assert meta["seed_peak_lambda_plus"] is None
        assert_allclose(
            streams["twin.dat"] - meta["parent_t"],
            np.arange(0, n + 1, cadence) * DT,
            rtol=0,
            atol=1e-12,
            err_msg="the relative grid is not a multiple of the cadence",
        )
    print("off-phase parent (member-anchored cadences, 4 streams): OK")


def test_zero_perturbation_bit_identity() -> None:
    # The second arm turns on the three per-state streams, for two
    # reasons: it exercises the measured stepper on *both* states
    # (``do_record`` is otherwise false throughout: ``outs.it_steps``
    # defaults to ``None``), and it makes each stream pair a
    # bit-identity assertion of its own, headers and column widths
    # included.  ``it_error_check`` must not exceed ``it_corrector``.
    streams = ["stats", "steps", "corrector"]
    for extra in (
        [],
        [
            "--outs.it_stats",
            "1",
            "--outs.it_steps",
            "1",
            "--outs.it_corrector",
            "1",
            "--outs.it_error_check",
            "1",
        ],
    ):
        with tempfile.TemporaryDirectory() as tmp:
            result = _run_twin(tmp, [*_twin_args(1.05, e0=0.0), *extra])
            assert "exact copy" in result.stdout
            cols = read_dat(Path(tmp) / "twin.dat")
            for name in TWIN_COLS[1:-1]:  # the difference columns
                assert (cols[name] == 0.0).all(), (
                    f"{name} nonzero with {extra}: twin stepping is "
                    "not bit-identical"
                )
            assert (cols["E_ref"] > 0).all()
            if extra:
                for name in streams:
                    ref = Path(tmp) / f"{name}.dat"
                    twin = Path(tmp) / f"{name}_twin.dat"
                    assert ref.exists() and twin.exists(), name
                    assert ref.read_bytes() == twin.read_bytes(), (
                        f"{name}_twin.dat differs from {name}.dat at "
                        "e0 = 0: the partner is not being stepped "
                        "bit-identically, or the two streams disagree "
                        "on format"
                    )
    print("e0 = 0 bit-identity (twin.dat + the three stream pairs): OK")


def test_members_match_solver() -> None:
    """Item 14 of the module docstring."""
    from dnsjax_lab.analysis.twin import read_twin_yspectra

    from dnsjax.analysis import read_pressure, read_state

    def stored(path: Path) -> np.ndarray:
        state = read_state(path, return_physical=False, return_spectral=True)
        return np.stack(state.spectral)

    n = 11
    # Every second step runs the measuring stepper, the others the plain.
    common = "--step.scheme cnab2 --outs.it_stats 2 --outs.it_steps 2"
    common += " --outs.it_corrector 1 --outs.it_error_check 1"
    common = [*common.split(), "--stop.max_sim_time", repr((n - 0.5) * DT)]
    reference = "--probes.modes 0,1;1,2 --probes.it_probes 2"
    reference += " --lowres.it_lowres 4 --lowres.pressure True"
    reference = [*reference.split(), *_LOWRES]
    with tempfile.TemporaryDirectory() as tmp:
        twin = Path(tmp) / "twin"
        twin.mkdir()
        held = ["--phys.block_mean_spanwise_velocity", "True"]
        cadence = ["--twin.it_yspectra", "3"]
        args = [*_twin_args(PARENT_T), *common, *reference, *held, *cadence]
        _run_twin(twin, args)
        for suffix in ("", "_twin"):
            alone = Path(tmp) / f"alone{suffix}"
            alone.mkdir()
            start = twin / f"state00000{suffix}.tar"
            args = ["--init.snapshot", str(start), *common]
            args += ["--outs.snapshot_save_initial", "False"]
            args += [] if suffix else reference
            _run_twin(alone, args, module="dnsjax")
            for name in ("stats", "steps", "corrector"):
                want = (alone / f"{name}.dat").read_text()
                assert "nan" not in want and want.count("\n") > n // 2
                got = (twin / f"{name}{suffix}.dat").read_text()
                assert got == want, f"{name}{suffix}.dat"
            assert "-dPdn'" in read_dat(alone / "stats.dat")
            (final,) = alone.glob("state*.tar")
            got = stored(twin / f"state00001{suffix}.tar")
            assert_array_equal(got, stored(final), f"final state{suffix}")

        alone = Path(tmp) / "alone"
        got, want = (d / "probes.bin" for d in (twin, alone))
        assert got.read_bytes() == want.read_bytes(), "probes.bin"
        files = sorted(p.name for p in (alone / "lowres").iterdir())
        assert files == sorted(p.name for p in (twin / "lowres").iterdir())
        assert len(files) == 3, files
        for name in files:
            got, want = (d / "lowres" / name for d in (twin, alone))
            assert_array_equal(stored(got), stored(want), name)
            got, want = (read_pressure(p).physical[0] for p in (got, want))
            assert_array_equal(got, want, name)

        # The last step is off this stream's grid: no sample there.
        t = read_twin_yspectra(twin).t
        steps = np.rint((t - t[0]) / DT).astype(int)
        assert steps.tolist() == [0, 3, 6, 9], steps
    print("each member is the solver's own run from its start: OK")


def test_error_check_running_max() -> None:
    """The convergence check covers every step since the previous sync.

    With ``it_error_check = it_corrector = 10`` over ten steps, each
    state's single corrector-stream row is its step-1 error -- the
    largest of the decaying sequence after the parent's raw IC -- and
    the closing ``err =`` (the maximum since the last check, over both
    states) must not fall below either.  A loop reading only the check
    step's own errors reports step 10's smaller ones.
    """
    import re

    with tempfile.TemporaryDirectory() as tmp:
        result = _run_twin(
            tmp,
            [
                *_twin_args(PARENT_T + 10 * DT),
                "--outs.it_corrector",
                "10",
                "--outs.it_error_check",
                "10",
            ],
        )
        firsts = []
        for name in ("corrector.dat", "corrector_twin.dat"):
            rows = [
                ln.split()
                for ln in (Path(tmp) / name).read_text().splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")
            ]
            firsts.append(float(f"{float(rows[0][2]):.3e}"))
        closing = float(re.findall(r"err = (\S+)", result.stdout)[-1])
        assert closing >= max(firsts), (
            f"closing err {closing:.3e} below the step-1 errors {firsts}: "
            "the check dropped an earlier step's error"
        )
    print("corrector check covers the whole interval: OK")


# ── Paired restart ───────────────────────────────────────────────────


def test_paired_restart_continuity() -> None:
    t_mid, t_end = 1.05, 1.1
    with (
        tempfile.TemporaryDirectory() as straight,
        tempfile.TemporaryDirectory() as split,
    ):
        stats_args = ["--outs.it_stats", "1"]
        _run_twin(straight, [*_twin_args(t_end), *stats_args])
        _run_twin(split, [*_twin_args(t_mid), *stats_args])
        # Resume from the final pair written at t_mid (isnap 1: the
        # IC pair is 00000).  The horizon is relative, so the child
        # asks for what is left of it.
        resume_args = list(_twin_args(t_end, t_start=t_mid))
        resume_args[1] = "state00001.tar"
        result = _run_twin(split, [*resume_args, *stats_args])
        assert "Resumed twin pair" in result.stdout
        assert "random perturbation" not in result.stdout

        # ``stats_twin.dat`` follows ``twin.dat``'s append-on-resume
        # path (a header only when the file is absent), so it takes the
        # same seam treatment.  The seam-duplicate equality below holds
        # column for column only because plane-Couette under the
        # default driving has no ``-dP`` column, which *would* differ
        # across the seam: the parent's final row carries the applied
        # force, the child's t0 row the wall-shear inference
        # (``driver.py``'s stream comment).
        for stream in ("twin.dat", "stats.dat", "stats_twin.dat"):
            ref = read_dat(Path(straight) / stream)
            got = read_dat(Path(split) / stream)
            # The split stream duplicates the seam sample (the parent's
            # final row and the child's t0 row hold the same state).
            seen: dict[float, int] = {}
            keep: list[int] = []
            for i, t in enumerate(np.round(got["t"], 10)):
                if t not in seen:
                    seen[t] = i
                    keep.append(i)
            assert len(got["t"]) == len(ref["t"]) + 1, stream  # one dup
            for name in ref:
                assert_allclose(
                    got[name][keep],
                    ref[name],
                    rtol=0,
                    atol=0,
                    err_msg=f"{stream}:{name}: resumed stream differs "
                    "from the uninterrupted run",
                )
            # The seam duplicate itself matches the row it duplicates.
            dup = [i for i in range(len(got["t"])) if i not in keep]
            assert len(dup) == 1, stream
            i_dup = dup[0]
            i_orig = seen[float(np.round(got["t"], 10)[i_dup])]
            for name in ref:
                assert got[name][i_dup] == got[name][i_orig], (
                    f"{stream}:{name}"
                )
    print("paired restart continuity (bit-exact, 3 streams): OK")


# ── Multi-process ────────────────────────────────────────────────────


def test_np2_run() -> None:
    r"""The multi-process path, binary streams included.

    The stream cadences are on here and in no other multi-process
    row: only a second *process* tells these paths apart from the
    single-process ones.  Every array a stream writes is assembled by
    a ``psum`` over both mesh axes so that rank 0 can pull it to the
    host, and every global array a jitted diagnostic reads must arrive
    as an *argument*.  Both are free on one process, where nothing is
    non-addressable: a diagnostic taking a sharded operator as a
    static argument would close over non-addressable arrays, which
    only a multi-process run rejects.
    """
    from dnsjax_lab.analysis.twin import (
        integrate_y,
        read_twin_ybudget,
        read_twin_yspectra,
    )
    from dnsjax_lab.analysis.twin.spectra import read_twin_spectra

    with tempfile.TemporaryDirectory() as tmp:
        _run_twin(
            tmp,
            [
                *_twin_args(1.03),
                "--twin.it_spectra",
                "1",
                "--twin.it_yspectra",
                "1",
                "--twin.it_ybudget",
                "1",
                "--twin.it_spectra3d",
                "1",
                "--twin.it_budget3d",
                "1",
                "--twin.it_lowres_delta",
                "1",
                "--lowres.it_lowres",
                "1",
                *_LOWRES,
                "--lowres.pressure",
                "True",
            ],
            np_count=2,
            np1=2,
        )
        cols = read_dat(Path(tmp) / "twin.dat")
        # The perturbation seed is device-count independent, so the
        # initial E_d matches the single-device runs' exactly (up to
        # the same cancellation floor).
        assert_allclose(cols["E_d"][0], E0, rtol=1e-10)
        assert (cols["E_d"] > 0).all()

        # The gathered marginals carry every device's mode block, not
        # only rank 0's: both integrate to twin.dat's own E_d.
        data = read_twin_yspectra(tmp)
        by_t = {round(t, 10): i for i, t in enumerate(np.round(cols["t"], 10))}
        assert data.t.shape[0] == cols["t"].shape[0]
        for k, t in enumerate(np.round(data.t, 10)):
            for marg in ("e_x", "e_z"):
                assert_allclose(
                    integrate_y(data, marg)[k].sum(),
                    cols["E_d"][by_t[t]],
                    rtol=1e-10,
                    err_msg=f"{marg} does not integrate to E_d at t={t}",
                )
        assert read_twin_ybudget(tmp).t.shape[0] == data.t.shape[0]

        # Same identity for the (kz, kx) plane, whose blocks are
        # gathered by the sibling collective.
        spec = read_twin_spectra(tmp)
        for k, t in enumerate(np.round(spec.t, 10)):
            assert_allclose(
                spec.e_delta[k].sum(), cols["E_d"][by_t[t]], rtol=1e-10
            )

        # The cubes, gathered by a third collective: kept whole, each
        # sums over both wavenumbers to the y-folded k-sum of a marginal.
        from dnsjax_lab.analysis.twin import read_twin_spectra3d

        from dnsjax.analysis import read_pressure

        cube = read_twin_spectra3d(tmp)
        assert np.array_equal(cube.t, data.t)
        profile = data["e_x"].sum(axis=-1)  # (n_t, 3, ny)
        half = (profile.shape[-1] + 1) // 2
        folded = 0.5 * (profile[..., :half] + profile[..., ::-1][..., :half])
        got = np.stack([cube[f"e_{c}"] for c in "uvw"], axis=1).sum((-1, -2))
        assert_allclose(got, folded, rtol=1e-10)
        for path in sorted((Path(tmp) / "lowres_delta").iterdir()):
            assert np.isfinite(read_pressure(path).physical[0]).all()
        assert len(list((Path(tmp) / "lowres").iterdir())) == data.t.size
    print("mpirun -np 2 (--dist.np1 2, every stream): OK")


# ── 3-D cubes and reduced snapshots ─────────────────────────────────


#: The reduced resolution these tests write at (the parent is 8 x 17 x 8).
_LOWRES = ["--lowres.nx", "4", "--lowres.ny", "9", "--lowres.nz", "4"]


def _host_reduce_delta(member: Path, isnap: int) -> np.ndarray:
    """The reduced difference of a full snapshot pair, on the host."""
    from dnsjax.analysis import read_state
    from dnsjax.fd import build_interpolation_matrix, grid_nodes
    from dnsjax.harmonics import stored_mode_counts

    name = f"state{isnap:05d}"
    a = np.stack(
        read_state(
            member / f"{name}.tar", return_physical=False, return_spectral=True
        ).spectral
    )
    b = np.stack(
        read_state(
            member / f"{name}_twin.tar",
            return_physical=False,
            return_spectral=True,
        ).spectral
    )
    T = build_interpolation_matrix(
        grid_nodes("cartesian", 17, "cgl"),
        grid_nodes("cartesian", 9, "cgl"),
        "cartesian",
        4,
    )
    out = np.einsum("ij,cjzx->cizx", T, b - a)
    out[:, 0] = out[:, -1] = 0.0
    pos, neg = stored_mode_counts(3)
    keep = list(range(pos)) + list(range(7 - neg, 7))
    return out[:, :, keep, :2]


def test_cubes_and_lowres() -> None:
    """Item 11 of the module docstring."""
    from dnsjax_lab.analysis.twin import (
        read_twin_budget3d,
        read_twin_spectra3d,
        read_twin_spectra3d_ref,
    )

    from dnsjax.analysis import read_pressure, read_state

    extra = [
        "--twin.it_spectra3d",
        "2",
        "--twin.it_budget3d",
        "2",
        "--twin.n_y3d",
        "4",
        "--twin.n_kz3d",
        "2",
        "--twin.it_lowres_delta",
        "2",
        # PARENT_IT is no multiple of 3: the cadence counts from it.
        "--lowres.it_lowres",
        "3",
        *_LOWRES,
        "--lowres.pressure",
        "True",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        member = Path(tmp)
        _run_twin(member, [*_twin_args(1.04), *extra])
        steps = [PARENT_IT + k for k in (0, 2, 4)]
        e = read_twin_spectra3d(member)
        assert e.it.tolist() == steps, e.it
        assert e["e_u"].shape[1:] == (5, 3, 4), e["e_u"].shape
        # Its rows run from the wall, where the difference is at rest, to
        # the centre.
        assert_allclose(e.wall_distance[[0, -1]], [0, 1], atol=1e-15)
        assert (np.diff(e.wall_distance) > 0).all(), e.wall_distance
        assert read_twin_spectra3d_ref(member).it.tolist() == steps
        b = read_twin_budget3d(member)
        assert b.it.tolist() == steps and len(b.fields) == 7
        for name in ("twin_spectra3d", "twin_budget3d"):
            meta = read_snapshot_meta(
                member / name / f"{name}_{PARENT_IT:010d}.tar"
            )
            assert meta["kind"] == name and meta["parent_it"] == PARENT_IT
        lowres = sorted(p.name for p in (member / "lowres").iterdir())
        assert lowres == [
            f"lowres_{PARENT_IT:010d}.tar",
            f"lowres_{PARENT_IT + 3:010d}.tar",
        ], lowres
        delta = sorted((member / "lowres_delta").iterdir())
        assert [int(p.stem.rsplit("_", 1)[1]) for p in delta] == steps
        assert not any("twin" in p.name for p in (member / "lowres").iterdir())
        # The final difference file against the final full pair.
        got = np.stack(
            read_state(
                delta[-1], return_physical=False, return_spectral=True
            ).spectral
        )
        want = _host_reduce_delta(member, 1)
        assert_allclose(got, want, rtol=0, atol=1e-13 * np.abs(want).max())
        dp = read_pressure(delta[-1]).physical[0]
        assert np.isfinite(dp).all() and np.abs(dp).max() > 0
        assert read_snapshot_meta(delta[-1])["lowres"]["field"] == "difference"
        # Resume from the final pair: every directory carries on.
        _run_twin(
            member,
            [
                *_twin_args(1.08, t_start=1.04),
                "--init.snapshot",
                str(member / "state00001.tar"),
                *extra,
            ],
        )
        assert read_twin_spectra3d(member).it.tolist() == [
            PARENT_IT + k for k in (0, 2, 4, 6, 8)
        ]

    # e0 = 0: an exact copy, so every difference output is exactly 0.
    with tempfile.TemporaryDirectory() as tmp:
        member = Path(tmp)
        _run_twin(member, [*_twin_args(1.02, e0=0.0), *extra])
        assert not np.any(read_twin_spectra3d(member)["e_u"])
        assert np.any(read_twin_spectra3d_ref(member)["r_u"])
        for path in (member / "lowres_delta").iterdir():
            st = read_state(path, return_physical=False, return_spectral=True)
            assert not any(np.any(c) for c in st.spectral), path
            assert not np.any(read_pressure(path).physical[0]), path
    print("3-D cubes and reduced snapshots (+ resume, e0 = 0): OK")


def _to_legacy(member: Path) -> None:
    """Rewrite a member's spectra into the pre-split, combined layout.

    What a member recorded before the reference had streams of its own
    holds: ``e_*`` and ``r_*`` (``e_delta`` and ``e_ref``) in one record,
    ``includes_ref: true``, no ``*_ref`` streams, and a ``twin.json``
    without the reference and 3-D cadence keys.
    """
    from dnsjax_lab.analysis.twin.yspectra import record_dtype

    def dtype_of(meta: dict, stem: str) -> np.dtype:
        if stem == "twin_spectra":
            shape = (int(meta["n2"]), int(meta["n3"]))
            names = ["e_delta"] + (["e_ref"] if meta["includes_ref"] else [])
            return np.dtype(
                [("t", "<f8")]
                + [(n, meta["value_dtype"], shape) for n in names]
            )
        if stem == "twin_spectra_ref":
            shape = (int(meta["n2"]), int(meta["n3"]))
            return np.dtype(
                [("t", "<f8"), ("e_ref", meta["value_dtype"], shape)]
            )
        return record_dtype(meta, stem)

    for stem in ("twin_spectra", "twin_yspectra"):
        meta = json.loads((member / f"{stem}.json").read_text())
        ref_meta = json.loads((member / f"{stem}_ref.json").read_text())
        diff = np.fromfile(member / f"{stem}.bin", dtype=dtype_of(meta, stem))
        ref = np.fromfile(
            member / f"{stem}_ref.bin", dtype=dtype_of(ref_meta, f"{stem}_ref")
        )
        assert np.array_equal(diff["t"], ref["t"])
        meta["includes_ref"] = True
        combined = np.zeros(diff.shape, dtype=dtype_of(meta, stem))
        for name in combined.dtype.names:
            combined[name] = (diff if name in diff.dtype.names else ref)[name]
        combined.tofile(member / f"{stem}.bin")
        (member / f"{stem}.json").write_text(json.dumps(meta))
        (member / f"{stem}_ref.bin").unlink()
        (member / f"{stem}_ref.json").unlink()
    record = json.loads((member / "twin.json").read_text())
    for key in (
        "it_spectra_ref",
        "it_yspectra_ref",
        "it_spectra3d",
        "it_spectra3d_ref",
        "it_budget3d",
    ):
        record.pop(key, None)
    (member / "twin.json").write_text(json.dumps(record))


def test_reference_split() -> None:
    """Item 12 of the module docstring."""
    from dnsjax_lab.analysis.twin import (
        read_twin_spectra,
        read_twin_spectra_ref,
        read_twin_yspectra,
        read_twin_yspectra_ref,
    )

    streams = ["--twin.it_spectra", "1", "--twin.it_yspectra", "1"]
    with tempfile.TemporaryDirectory() as tmp:
        member = Path(tmp)
        _run_twin(member, [*_twin_args(1.03), *streams])
        merged, ref = (
            read_twin_yspectra(member),
            read_twin_yspectra_ref(member),
        )
        assert np.array_equal(merged.t, ref.t)
        for name, values in ref.fields.items():
            assert np.array_equal(merged[name], values), name
        assert not merged.meta["includes_ref"]
        spec, spec_ref = (
            read_twin_spectra(member),
            read_twin_spectra_ref(member),
        )
        assert np.array_equal(spec.t, spec_ref.t)
        assert np.array_equal(spec.e_ref, spec_ref.e_ref)

        # The pre-split layout resumes combined, with no reference
        # stream, and reads exactly as before.
        _to_legacy(member)
        _run_twin(
            member,
            [
                *_twin_args(1.05, t_start=1.03),
                "--init.snapshot",
                str(member / "state00001.tar"),
                *streams,
            ],
        )
        assert not (member / "twin_yspectra_ref.bin").exists()
        assert not (member / "twin_spectra_ref.bin").exists()
        legacy = read_twin_yspectra(member)
        assert legacy.meta["includes_ref"] and legacy.t.size == 6
        assert np.isfinite(legacy["r_x"]).all()
        assert np.isfinite(read_twin_spectra(member).e_ref).all()

    # Another reference cadence: its own samples, nan rows when merged.
    with tempfile.TemporaryDirectory() as tmp:
        member = Path(tmp)
        _run_twin(
            member,
            [*_twin_args(1.04), *streams, "--twin.it_yspectra_ref", "2"],
        )
        ref = read_twin_yspectra_ref(member)
        assert ref.t.size == 3, ref.t
        merged = read_twin_yspectra(member)
        missing = np.isnan(merged["r_x"]).any(axis=(1, 2, 3))
        assert missing.tolist() == [False, True, False, True, False]
    print("reference split, its own cadence, legacy resume: OK")


# ── Non-finite guard ─────────────────────────────────────────────────


def test_nan_guard_exit3() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_twin(
            tmp,
            [
                *_twin_args(1.3, e0=1e12),
                # Disarm the corrector-divergence stop so the state
                # explodes to non-finite instead of stopping cleanly.
                "--step.corrector_tolerance",
                "1e300",
                "--outs.nbuffer",
                "1",
                "--outs.it_error_check",
                "5",
            ],
            expect=3,
        )
        _expect_error(result, "FATAL: non-finite")
    print("non-finite guard (exit 3): OK")


# ── Spectra stream + integral lengths ────────────────────────────────


def test_spectra_stream() -> None:
    """Write, read back, cross-check and append the spectra stream.

    Item 7 of the module docstring.
    """
    from dnsjax_lab.analysis.twin.lengths import integral_lengths, partner_of
    from dnsjax_lab.analysis.twin.spectra import (
        decorrelation_ratio,
        read_twin_spectra,
    )

    from dnsjax.analysis import read_state

    t_mid, t_end = 1.05, 1.1
    with tempfile.TemporaryDirectory() as tmp:
        spectra_args = ["--twin.it_spectra", "1"]
        _run_twin(tmp, [*_twin_args(t_mid), *spectra_args])
        resume_args = list(_twin_args(t_end, t_start=t_mid))
        resume_args[1] = "state00001.tar"
        _run_twin(tmp, [*resume_args, *spectra_args])

        data = read_twin_spectra(tmp)
        n = round((t_end - PARENT_T) / DT)
        assert data.t.shape[0] == n + 1  # seam duplicate dropped
        assert_allclose(
            data.t, PARENT_T + np.arange(n + 1) * DT, rtol=0, atol=1e-12
        )
        assert data.e_delta.shape == (n + 1, 7, 4)
        assert data.e_ref is not None
        assert data.kz.shape == (7,) and data.kx.shape == (4,)

        # Cross-check against twin.dat (the sum identity, end to end
        # through the binary round trip).
        cols = read_dat(Path(tmp) / "twin.dat")
        e_by_t = dict(zip(np.round(cols["t"], 10), cols["E_d"], strict=True))
        for k, t in enumerate(np.round(data.t, 10)):
            assert_allclose(data.e_delta[k].sum(), e_by_t[t], rtol=1e-10)
        ratio = decorrelation_ratio(data)
        assert np.isfinite(ratio[np.asarray(data.e_ref) > 0]).all()

        # The final pair feeds the integral-length diagnostic.
        final = Path(tmp) / "state00002.tar"
        assert partner_of(final) == Path(tmp) / "state00002_twin.tar"
        lengths = integral_lengths(final, partner_of(final))
        lz = 3.7699111843077517
        # Of the streaks alone: the mean mode is no part of it.
        ref, twin = (
            np.stack(
                read_state(
                    p, return_physical=False, return_spectral=True
                ).spectral
            )
            for p in (final, partner_of(final))
        )
        centre = (twin - ref)[:, ref.shape[1] // 2, :, 0]
        assert_allclose(
            lengths["variance"], (np.abs(centre[:, 1:]) ** 2).sum(-1)
        )
        assert (lengths["variance"] > 0).all()
        assert np.isfinite(lengths["l_z"]).all()
        assert (lengths["l_z"] > 0).all() and (lengths["l_z"] <= lz / 2).all()
        assert np.isfinite(lengths["l_y"]).all()
        assert (lengths["l_y"] > 0).all() and (lengths["l_y"] <= 2).all()

        # A pair from two different writes is refused: both snapshots
        # are real and readable, and the difference of two unrelated
        # states would otherwise pass for a difference field.
        try:
            integral_lengths(final, partner_of(Path(tmp) / "state00001.tar"))
        except ValueError as exc:
            assert "not at the same time" in str(exc), exc
        else:
            raise AssertionError(
                "integral_lengths accepted a mismatched snapshot pair"
            )

        # A stream file without its sidecar is refused loudly.
        (Path(tmp) / "twin_spectra.json").unlink()
        resume2 = list(_twin_args(1.15, t_start=t_end))
        resume2[1] = "state00002.tar"
        result = _run_twin(tmp, [*resume2, *spectra_args], expect=1)
        _expect_error(result, "without its twin_spectra.json sidecar")
    print("spectra stream (round trip, append, lengths): OK")


# ── Budget closure ───────────────────────────────────────────────────


def _closure_residuals(member: Path) -> ClosureResiduals:
    r"""Relative budget-closure residuals of one member directory.

    Wraps :func:`dnsjax_lab.analysis.twin.series.closure_residuals`
    (which owns the definition and the structural validation) and also
    asserts the exact sum-consistency of the ``*_tot`` columns, a
    writer-side property of the stream rather than a physics one, so
    it belongs here rather than in the reader.
    """
    series = read_twin(member)
    bg = series.budget
    assert bg is not None, "no twin_budget.dat"
    p_all = [n for n in bg if n.startswith("P_") and n != "P_tot"]
    t_all = [n for n in bg if n.startswith("T_") and n != "T_tot"]
    assert_allclose(
        bg["P_tot"], sum(bg[n] for n in p_all), rtol=1e-10, atol=1e-300
    )
    assert_allclose(
        bg["T_tot"], sum(bg[n] for n in t_all), rtol=1e-10, atol=1e-300
    )
    assert_allclose(
        bg["eps_tot"],
        bg["eps_dU"] + bg["eps_du1"] + bg["eps_du2"],
        rtol=1e-12,
    )
    resid = closure_residuals(series)
    assert resid.n_samples >= 5, f"only {resid.n_samples} budget samples"
    assert_allclose(resid.dt, DT, rtol=1e-9)
    return resid


def test_budget_closure() -> None:
    r"""`$dE_X/dt = P_X + T_X - \epsilon_X$` closes on a real run.

    The residual is truncation error (its parts:
    :func:`dnsjax_lab.analysis.twin.series.closure_residuals`): the
    mean component closes to `$O(10^{-5})$` and the fluctuating ones to
    a few percent at 16x33x16.

    **This case does not assert refinement, and its bounds are loose
    on purpose.**  A six-run sweep (``--seed`` 3/5/7 x
    default/``--mean-free``) shows neither a refinement assertion nor
    a tight bound survives the seed:

    ======  =========  =======  =======  =======
    seed    mode       du1 (c)  du1 (f)  T_tot (f)
    ======  =========  =======  =======  =======
    3       default    0.038    0.063    0.014
    3       mean-free  0.109    0.020    0.035
    5       default    0.262    0.015    0.022
    5       mean-free  0.082    0.044    0.121
    7       default    0.183    0.012    0.034
    7       mean-free  0.045    0.013    0.072
    ======  =========  =======  =======  =======

    Fine ``du1`` spans 0.012 to 0.063, a 5.1x swing, and 0.013 to
    0.044 with ``--mean-free`` alone; ``fine < coarse`` fails in two
    of the six runs (seed 3 default on ``du1``, seed 5 mean-free on
    ``T_tot``), again in both modes.  Two rungs one seed apart cannot
    separate convergence from the draw, so the convergence claim lives
    where it has the evidence: ``lab/tests/test_twin_budget.py``
    asserts it at ``fd_order = 8`` off *stepped* parents, where it holds
    for all fifteen (configuration, seed) combinations.  What stays
    here is the cheap structural guard of the module docstring's
    item 8, ``--mean-free`` its control.
    """
    parent16 = _SESSION / "parent16.tar"
    result = run_live(
        [
            sys.executable,
            __file__,
            "--build-parent",
            "16",
            "33",
            "16",
            str(parent16),
        ]
    )
    assert result.returncode == 0, "parent16 build failed"

    resids: dict[str, ClosureResiduals] = {}
    for label, parent in (("coarse", PARENT), ("fine", parent16)):
        with tempfile.TemporaryDirectory() as tmp:
            args = _twin_args(1.5, e0=1e-4)
            args[1] = str(parent)
            _run_twin(
                tmp,
                [*args, "--twin.bins", "True", "--twin.it_budget", "5"],
            )
            resids[label] = _closure_residuals(Path(tmp))
    coarse, fine = resids["coarse"], resids["fine"]
    mode = "mean-free partner" if MEAN_FREE else "default partner"
    mode += f", seed {SEED}"
    print(
        f"closure residuals [{mode}]: "
        f"coarse={coarse.components} fine={fine.components}"
    )
    # Bounds: ~3x over the worst of the docstring's six-run sweep, which
    # says why they are looser than ~2x and why nothing here asserts
    # refinement.
    assert coarse["dU"] < 1e-3 and fine["dU"] < 1e-3
    assert fine["du1"] < 0.20 and fine["du2"] < 0.10
    assert fine["T_tot"] < 0.35
    print("budget closure: OK")


# ── Driver-level guards ──────────────────────────────────────────────


def test_guards() -> None:
    # Missing twin.e0.
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_twin(tmp, ["--init.snapshot", str(PARENT)], expect=1)
        _expect_error(result, "configure the [twin] section")

    # A parent recording a configured [force] section.
    with tempfile.TemporaryDirectory() as tmp:
        args = _twin_args(1.02)
        args[1] = str(PARENT_FORCED)
        result = _run_twin(tmp, args, expect=1)
        _expect_error(result, "[force] section is not supported")

    # A parent of the other precision: one line, as from ``dnsjax``.
    with tempfile.TemporaryDirectory() as tmp:
        args = [*_twin_args(1.02), "--res.double_precision", "False"]
        result = _run_twin(tmp, args, expect=1)
        _expect_error(result, "dnsjax-twin: error: precision:")
        assert "Traceback" not in result.stderr, result.stderr

    # Partner without twin.json (e.g. a fresh start pointed at a twin
    # run's own output).
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(PARENT, Path(tmp) / "seed.tar")
        shutil.copy(PARENT, Path(tmp) / "seed_twin.tar")
        args = _twin_args(1.02)
        args[1] = "seed.tar"
        result = _run_twin(tmp, args, expect=1)
        _expect_error(result, "no twin.json member record")

    # twin.json without a partner for the pointed snapshot.
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "twin.json").write_text("{}")
        result = _run_twin(tmp, _twin_args(1.02), expect=1)
        _expect_error(result, "already holds a twin trajectory")

    # Stale streams without twin.json, not only twin.dat: a fresh start
    # refuses every file the driver appends to (``driver._STREAM_FILES``
    # says why).
    for stale in ("twin.dat", "stats_twin.dat", "twin_yspectra.json"):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / stale).write_text("stale\n")
            result = _run_twin(tmp, _twin_args(1.02), expect=1)
            _expect_error(result, f"stale {stale}")

    # An odd res.nz is refused at parse, whatever streams are on: it
    # is a Fourier axis, and at an odd count the stored band would be
    # asymmetric (the highest negative mode having no positive
    # partner), which is also why ``_fold_kz`` could not fold it.  The
    # refusal is the parameter layer's; the driver carries no
    # stream-conditional one.
    with tempfile.TemporaryDirectory() as tmp:
        odd = ["--res.nz", "7", "--init.force_resume", "True"]
        for extra in ([], ["--twin.it_yspectra", "1"]):
            result = _run_twin(
                tmp, [*_twin_args(1.02), *odd, *extra], expect=1
            )
            _expect_error(result, "must be even")

    # Resume guards need a real member directory.
    with tempfile.TemporaryDirectory() as tmp:
        _run_twin(tmp, _twin_args(1.02))
        resume_args = list(_twin_args(1.04, t_start=1.02))
        resume_args[1] = "state00001.tar"

        # twin.json mismatch (a different seed).
        bad_seed = list(resume_args)
        bad_seed[bad_seed.index("3")] = "99"
        result = _run_twin(tmp, bad_seed, expect=1)
        _expect_error(result, "differs in: seed")

        # Trajectory-defining change on a paired resume.
        result = _run_twin(tmp, [*resume_args, "--phys.re", "500"], expect=1)
        _expect_error(result, "changed on a twin pair resume")

        # Inconsistent (t, it) pair: replace the partner with the IC
        # partner (earlier clock).  Last: it corrupts the directory.
        shutil.copy(
            Path(tmp) / "state00000_twin.tar",
            Path(tmp) / "state00001_twin.tar",
        )
        result = _run_twin(tmp, resume_args, expect=1)
        _expect_error(result, "the pair is inconsistent")

        # A second run from the first pair, killed between the writes of
        # the next one (``_twin_kill.py``).
        again = list(_twin_args(1.02))
        again[1] = "state00000.tar"
        killer = str(Path(__file__).resolve().parent / "_twin_kill.py")
        _run_twin(tmp, again, expect=9, module=killer)
        assert (Path(tmp) / "state00001.tar").exists()
        assert not (Path(tmp) / "state00001_twin.tar").exists()
        result = _run_twin(tmp, resume_args, expect=1)
        _expect_error(result, "has no partner snapshot")

    # Cubes on a grid without the symmetry their fold needs: refused
    # before ``twin.json``, so that a corrected launch starts afresh.
    # The parent runs on that grid too: a recorded ``geo.grid_type``
    # would refuse the file.
    with tempfile.TemporaryDirectory() as tmp:
        grid, member = Path(tmp) / "grid.txt", Path(tmp) / "member"
        member.mkdir()
        y = np.cos(np.pi * np.arange(_NY) / (_NY - 1))
        np.savetxt(grid, y + 0.05 * (1 - y**2))
        parent = f"--phys.system plane-couette --phys.re 400 --res.nx {_NX} "
        parent += f"--res.ny {_NY} --res.nz {_NZ} --geo.wall_grid {grid} "
        parent += f"--stop.max_sim_time {DT / 2}"
        _run_twin(tmp, parent.split(), module="dnsjax")
        args = [*_twin_args(1.02), "--twin.it_spectra3d", "1"]
        args[1] = str(Path(tmp) / "state00000.tar")
        result = _run_twin(member, args, expect=1)
        _expect_error(result, "not symmetric about it")
        # The run status file is all it leaves.
        assert os.listdir(member) == ["TERMINATED"], os.listdir(member)
    print("driver-level guards: OK")


def test_yspectra_streams() -> None:
    r"""``twin_yspectra.bin`` / ``twin_ybudget.bin`` end to end.

    Item 13 of the module docstring.  The first member turns
    ``twin.bins`` on so ``twin.dat`` carries the columns to check
    against, and ``twin.x0_planes`` so the plane's layout, off by
    default, is exercised.  ``twin.x0_planes`` and ``twin.spectra_ref``
    are *static* flags of the diagnostics, not write-time filters (a
    branch switched off is never traced), so each is exercised by a
    run, not by the writer alone.
    """
    from dnsjax_lab.analysis.twin import (
        bin_energies,
        integrate_y,
        read_twin_spectra,
        read_twin_ybudget,
        read_twin_yspectra,
    )

    t_mid, t_end = 1.05, 1.1
    with tempfile.TemporaryDirectory() as tmp:
        extra = [
            "--twin.bins",
            "True",
            "--twin.x0_planes",
            "True",
            "--twin.it_budget",
            "1",
            "--twin.it_yspectra",
            "1",
            "--twin.it_ybudget",
            "1",
        ]
        _run_twin(tmp, [*_twin_args(t_mid), *extra])
        resume_args = list(_twin_args(t_end, t_start=t_mid))
        resume_args[1] = "state00001.tar"
        _run_twin(tmp, [*resume_args, *extra])

        n = round((t_end - PARENT_T) / DT)
        data = read_twin_yspectra(tmp)
        assert data.t.shape[0] == n + 1  # seam duplicate dropped
        assert_allclose(
            data.t, PARENT_T + np.arange(n + 1) * DT, rtol=0, atol=1e-12
        )
        ny = params.res.ny
        assert data["e_x"].shape == (n + 1, 3, ny, 4)
        assert data["e_z"].shape == (n + 1, 3, ny, 4)
        assert data["e_xz00"].shape == (n + 1, 3, ny)
        assert data.meta["suffixes"] == ["x", "z", "x0", "xz00"]
        assert "r_x" in data.fields  # twin.spectra_ref default
        # The mode written on its own is the plane's first column.
        assert_allclose(data["e_xz00"], data["e_x0"][..., 0], rtol=0, atol=0)

        cols = read_dat(Path(tmp) / "twin.dat")
        by_t = {round(t, 10): i for i, t in enumerate(np.round(cols["t"], 10))}
        bins = bin_energies(data)
        for k, t in enumerate(np.round(data.t, 10)):
            i = by_t[t]
            for marg in ("e_x", "e_z"):
                assert_allclose(
                    integrate_y(data, marg)[k].sum(),
                    cols["E_d"][i],
                    rtol=1e-10,
                    err_msg=f"{marg} does not integrate to E_d at t={t}",
                )
            # Every twin.bins column, the per-component streak split
            # included.
            assert set(bins) == {
                "E_dU",
                "E_du1",
                "E_du1_x",
                "E_du1_y",
                "E_du1_z",
                "E_du2",
            }, sorted(bins)
            for name in bins:
                assert_allclose(
                    bins[name][k], cols[name][i], rtol=1e-9, atol=1e-30
                )
            # The three bins partition E_d (parse-precision limited).
            # Checked here rather than on a default run: twin.bins is
            # off by default, so these columns exist only in this case.
            assert_allclose(
                cols["E_dU"][i] + cols["E_du1"][i] + cols["E_du2"][i],
                cols["E_d"][i],
                rtol=1e-12,
                err_msg=f"the three bins do not partition E_d at t={t}",
            )

        budget = read_twin_ybudget(tmp)
        assert budget.t.shape[0] == n + 1
        assert budget.meta["terms"][0] == "P_U"
        bud = read_dat(Path(tmp) / "twin_budget.dat")
        b_by_t = {
            round(t, 10): i for i, t in enumerate(np.round(bud["t"], 10))
        }
        # Spelt out rather than imported: this is the stored record's
        # shape, so an unintended change to the term tuple should
        # fail here.
        assert budget.meta["terms"] == [
            "P_U",
            "P_r",
            "T_ref",
            "T_self",
            "V",
            "eps",
            "Wp",
        ], budget.meta["terms"]
        for k, t in enumerate(np.round(budget.t, 10)):
            i = b_by_t[t]
            p_sum = (
                integrate_y(budget, "P_U_x")[k].sum()
                + integrate_y(budget, "P_r_x")[k].sum()
            )
            assert_allclose(p_sum, bud["P_tot"][i], rtol=1e-9)
            assert_allclose(
                -integrate_y(budget, "V_z")[k].sum(),
                bud["eps_tot"][i],
                rtol=1e-9,
            )

        # ``twin.spectra_ref = False`` drops the reference half of
        # *both* spectra streams, and the programs must still trace and
        # record with that branch absent.
        with tempfile.TemporaryDirectory() as tmp2:
            _run_twin(
                tmp2,
                [
                    *_twin_args(t_mid),
                    "--twin.it_yspectra",
                    "1",
                    "--twin.it_spectra",
                    "1",
                    "--twin.spectra_ref",
                    "False",
                ],
            )
            lean = read_twin_yspectra(tmp2)
            assert lean.meta["includes_ref"] is False
            assert set(lean.fields) == {"e_x", "e_z", "e_xz00"}, lean.fields
            assert read_twin_spectra(tmp2).e_ref is None
            # The kept half is unchanged by the flag.
            assert lean["e_x"].shape[1:] == (3, ny, 4)

        # ``twin.x0_planes`` off, the default: the plane is absent
        # from both streams, and the mode that replaces it holds what
        # the plane's first column held above.
        with tempfile.TemporaryDirectory() as tmp4:
            _run_twin(
                tmp4,
                [
                    *_twin_args(t_mid),
                    "--twin.it_yspectra",
                    "1",
                    "--twin.it_ybudget",
                    "1",
                ],
            )
            lean_y = read_twin_yspectra(tmp4)
            lean_b = read_twin_ybudget(tmp4)
            assert lean_y.meta["suffixes"] == ["x", "z", "xz00"]
            assert lean_b.meta["suffixes"] == ["x", "z", "xz00"]
            assert not [n for n in lean_y.fields if n.endswith("_x0")]
            assert not [n for n in lean_b.fields if n.endswith("_x0")]
            # Same trajectory as the run above, so the same numbers --
            # the three bins included: they need the ``k_x`` marginal
            # and the ``(0, 0)`` mode, not the plane.
            keep = np.isin(np.round(lean_y.t, 10), np.round(data.t, 10))
            take = np.isin(np.round(data.t, 10), np.round(lean_y.t, 10))
            assert_allclose(
                lean_y["e_xz00"][keep], data["e_x0"][take][..., 0], rtol=0
            )
            lean_bins = bin_energies(lean_y)
            for name, value in bins.items():
                assert_allclose(
                    lean_bins[name][keep], value[take], rtol=1e-12, atol=0
                )

        # A .bin without its sidecar is refused, not guessed at.
        (Path(tmp) / "twin_yspectra.json").unlink()
        resume2 = list(_twin_args(t_end + 0.05, t_start=t_end))
        resume2[1] = "state00002.tar"
        result = _run_twin(tmp, [*resume2, *extra], expect=1)
        _expect_error(result, "without its twin_yspectra.json sidecar")
    print("wall-normal-resolved streams (round trip, identities): OK")


if __name__ == "__main__":
    if _OUT is not None:  # --build-parent worker invocation
        _build_parents()
        sys.exit(0)
    if shutil.which("mpirun") is None:
        print("mpirun not on PATH; skipping the twin driver tests.")
        sys.exit(0)
    _tests = [
        test_fresh_start_e0_exact,
        test_offphase_parent_grid,
        test_zero_perturbation_bit_identity,
        test_members_match_solver,
        test_error_check_running_max,
        test_paired_restart_continuity,
        test_np2_run,
        test_nan_guard_exit3,
        test_spectra_stream,
        test_yspectra_streams,
        test_budget_closure,
        test_guards,
        test_cubes_and_lowres,
        test_reference_split,
    ]
    if "--only" in sys.argv:
        frag = sys.argv[sys.argv.index("--only") + 1]
        _tests = [t for t in _tests if frag in t.__name__]
        assert _tests, f"--only {frag!r} matches no test"
    _build_parents()
    for _t in _tests:
        _t()
    shutil.rmtree(_SESSION, ignore_errors=True)
    print("All twin driver tests passed.")
