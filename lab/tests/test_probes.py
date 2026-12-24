r"""Spectral-mode probe stream tests (``dnsjax_lab.extensions.probes``).

Offline part (default), on a 4-device ``(np0, np1) = (2, 2)`` mesh as
in ``test_twin_unit.py``, so both mode axes are sharded:

1. ``build_mode_extractor`` returns the exact stored columns for
   modes owned by every mesh position -- including the mean mode
   ``(0,0)`` and modes whose owner is a non-zero device on one or
   both axes (the sharded-gather class that single-device runs cannot
   exercise) -- bit-exact against a closed-form ``(c, y, i2, i3)``
   state built per device (``snapshot.assemble_local_shards``).
2. The same gather on a **cylindrical/annular** system converts every
   column out of the solver's decoupled `$u_\pm$` basis: the written
   stream is physical whatever the solver carries.
   A sidecar's azimuthal wavenumbers are the physical ones of a wedge.
3. ``ProbeStream`` writer semantics: record/auto-flush/final-flush
   byte layout (read back through the
   ``dnsjax_lab.analysis.response.probes`` reader), append-on-matching-
   sidecar, the provenance keys (``state``, ``parent_it``) recorded but
   never matched, hard rejection of a mismatched sidecar and of a
   sidecar-less ``probes.bin``, the atomic sidecar write (a partial
   write never makes the path exist), and the non-finite scan message.
4. ``harmonics.parse_mode_pairs`` syntax errors and the ``probes``
   extension's validate (pairing, range, fixed time step), dispatched
   through ``validate_parameters``.

MPI part (skipped with ``--unit-only`` or when ``mpirun`` is absent):
solver-integration runs in temporary directories,

- a laminar plane-Poiseuille run (``mpirun -np 1``) with per-step
  probes: uniform sample times ``t = 0, dt, ..., t_stop`` including
  the cadence-aligned final sample, probe values at the laminar
  roundoff floor, and the reader's ``mean_profile`` / ``re_tau``
  reproducing the laminar profile (`$Re_\tau = \sqrt{2 Re}$`);
- a random-IC **pipe** run whose ``t = 0`` samples are compared
  column-for-column, to roundoff, against the IC snapshot's stored
  spectral data -- the only check that the state ``__main__`` hands
  the stream is the solver-basis one the extractor assumes;
- a random-IC run (``mpirun -np 2 --dist.np1 2``, real multi-process)
  probing a mode owned by the second ``np1`` shard: finite, nonzero
  probe values through the same reader.

Usage::

    uv run python lab/tests/test_probes.py [--unit-only]
"""

from __future__ import annotations

import os
import sys

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

# Set ``params`` and the ``probes`` extension singleton, then configure
# JAX, before importing ``sharding`` (the ``dnsjax.bootstrap`` order).
from dnsjax_lab.extensions import probes_params  # noqa: E402

from dnsjax.bootstrap import (  # noqa: E402
    configure_jax_platform,
    platform_from_argv,
)
from dnsjax.parameters import derived_params, params  # noqa: E402

NY = 6
params.phys.system = "plane-poiseuille"
params.res.nx = 8  # 4 true kx modes; nx_spec = 4 -> 2 per np1 shard
params.res.ny = NY
params.res.nz = 8  # 7 true kz modes; nz_spec = 8 -> 4 per np0 shard
params.res.fd_order = 4
params.res.double_precision = True
params.dist.np0 = 2
params.dist.np1 = 2
# Probed modes cover every mesh position: (0,0) mean mode on device
# (0,0); (5,0) owned by np0-shard 1; (0,2) by np1-shard 1; (5,2) by
# the (1,1) corner; (3,1) interior of shard (0,0).
MODES = [(0, 0), (5, 0), (0, 2), (5, 2), (3, 1)]
probes_params.modes = ";".join(f"{a},{b}" for a, b in MODES)
probes_params.it_probes = 1
params.outs.nbuffer = 3
# The sidecar records the wall-normal grid; no geometry module is
# imported in the offline part, so provide it directly.
import numpy as np  # noqa: E402

derived_params.wall_normal_grid = [
    float(v) for v in np.linspace(1.0, -1.0, NY)
]
configure_jax_platform(platform_from_argv())

import shutil  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import _repo  # noqa: E402, F401 -- the core suite's helpers
from _live import run_live  # noqa: E402
from dnsjax_lab.analysis.response.probes import (  # noqa: E402
    mean_profile,
    re_tau,
    read_probes,
)
from dnsjax_lab.extensions.probes import (  # noqa: E402
    ProbeStream,
    build_mode_extractor,
)
from jax import numpy as jnp  # noqa: E402
from numpy.testing import (  # noqa: E402
    assert_allclose,
    assert_array_equal,
)

from dnsjax.harmonics import parse_mode_pairs  # noqa: E402
from dnsjax.parameters import validate_parameters  # noqa: E402
from dnsjax.snapshot import assemble_local_shards  # noqa: E402


def _mode_column(i2: int, i3: int, scale: float = 1.0) -> np.ndarray:
    """Closed-form reference column ``(3, NY)`` for mode (i2, i3)."""
    c = np.arange(3)[:, None]
    j = np.arange(NY)[None, :]
    return scale * (
        (c + 10.0 * j + 100.0 * i2 + 1000.0 * i3) + 1j * (i2 - i3 + 0.5)
    )


def _make_state(scale: float = 1.0, nan_mode: tuple | None = None):
    """Sharded spectral state whose every true mode holds the formula."""

    def fill_local(buf, kz_start, nkz, kx_start, nkx):
        for li in range(nkz):
            for lj in range(nkx):
                g2, g3 = kz_start + li, kx_start + lj
                col = _mode_column(g2, g3, scale)
                if nan_mode == (g2, g3):
                    col[1, 2] = np.nan
                buf[:, :, li, lj] = col

    return assemble_local_shards(fill_local)


# ── Offline: sharded extractor ───────────────────────────────────────


def test_extractor_multi_device() -> None:
    """The gather returns the exact owned columns for every mesh position."""
    state = _make_state()
    out = np.asarray(build_mode_extractor(MODES)(state))
    assert out.shape == (len(MODES), 3, NY)
    for k, (i2, i3) in enumerate(MODES):
        assert_array_equal(
            out[k], _mode_column(i2, i3), err_msg=f"mode ({i2},{i3})"
        )


def test_extractor_solver_basis() -> None:
    r"""On a cylindrical/annular system the gather leaves the solver basis.

    The state layout is geometry-independent and ``params.phys.system``
    (read at build time) is the only geometry input the extractor
    takes, so scoping that field exercises the conversion on this
    module's mesh.  Checks the map and its direction, on every mesh
    position (an identity or an inverted map would fail).
    """
    from dnsjax_lab.extensions.probes import _component_labels

    from dnsjax.geometries.wall_bounded._base import from_pm_basis

    saved = params.phys.system
    params.phys.system = "pipe"  # any cylindrical / annular flow
    try:
        out = np.asarray(build_mode_extractor(MODES)(_make_state()))
        labels = _component_labels(3)
    finally:
        params.phys.system = saved

    assert labels == ["u_z", "u_r", "u_theta"], labels
    for k, (i2, i3) in enumerate(MODES):
        stored = _mode_column(i2, i3)
        assert_array_equal(
            out[k],
            np.asarray(from_pm_basis(jnp.asarray(stored))),
            err_msg=f"mode ({i2},{i3})",
        )
        # Guard the guard: the map is not the identity here, so the
        # comparison above cannot pass on an unconverted column.
        assert not np.array_equal(out[k], stored), f"mode ({i2},{i3})"


def test_mode_harmonics() -> None:
    """A sidecar's wavenumbers: signed, and physical on a wedge."""
    from dnsjax_lab.extensions._stream import mode_harmonics

    # complex_harmonics(8) = [0, 1, 2, 3, -3, -2, -1].
    assert mode_harmonics([(5, 0), (3, 1)]) == [[-2, 0], [3, 1]]
    saved = params.phys.system, params.geo.m0
    params.phys.system, params.geo.m0 = "pipe", 2
    try:
        assert mode_harmonics([(5, 0), (3, 1)]) == [[-4, 0], [6, 1]]
    finally:
        params.phys.system, params.geo.m0 = saved


# ── Offline: ProbeStream writer ──────────────────────────────────────


def test_probe_stream_roundtrip() -> None:
    """The probe stream's record layout, flushing, appending and reading."""
    state = _make_state()
    scaled = _make_state(scale=2.0)
    with tempfile.TemporaryDirectory() as tmp:
        stream = ProbeStream(state, tmp)
        assert stream.record(state, 0.0) is None
        assert stream.record(scaled, 0.5) is None
        # Third record fills nbuffer = 3 -> checked auto-flush.
        assert stream.record(state, 1.0) is None
        assert (Path(tmp) / "probes.bin").exists()
        assert stream.record(scaled, 1.5) is None
        assert stream.flush() is None
        assert stream.flush() is None  # empty buffer: no-op

        data = read_probes(tmp)
        assert data.t.tolist() == [0.0, 0.5, 1.0, 1.5]
        assert data.modes.tolist() == [list(m) for m in MODES]
        assert data.component_labels == ["u_x", "u_y", "u_z"]
        assert data.u.shape == (4, len(MODES), 3, NY)
        for k, (i2, i3) in enumerate(MODES):
            assert_array_equal(data.u[0, k], _mode_column(i2, i3))
            assert_array_equal(data.u[1, k], _mode_column(i2, i3, 2.0))
        assert_array_equal(data.y, np.linspace(1.0, -1.0, NY))
        # complex_harmonics(8) = [0, 1, 2, 3, -3, -2, -1]: index 5 = -2.
        assert data.wavenumbers[MODES.index((5, 0))].tolist() == [-2, 0]

        # Append: a fresh stream against the matching sidecar.
        stream2 = ProbeStream(state, tmp)
        stream2.record(state, 2.0)
        assert stream2.flush() is None
        assert read_probes(tmp).t.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]


def test_probe_stream_provenance() -> None:
    """The sidecar names the state probed; old sidecars still append."""
    import json

    state = _make_state()
    with tempfile.TemporaryDirectory() as tmp:
        ProbeStream(state, tmp)
        meta = json.loads((Path(tmp) / "probes.json").read_text())
        assert meta["state"] == "run" and meta["parent_it"] is None, meta
    with tempfile.TemporaryDirectory() as tmp:
        stream = ProbeStream(state, tmp, probed="reference", parent_it=1594)
        stream.record(state, 0.0)
        assert stream.flush() is None
        sidecar = Path(tmp) / "probes.json"
        meta = json.loads(sidecar.read_text())
        assert meta["state"] == "reference", meta
        assert meta["parent_it"] == 1594, meta
        assert read_probes(tmp).meta["parent_it"] == 1594
        # A sidecar written before the keys existed: still appended to,
        # and left as written (provenance is not matched).
        for key in ("state", "parent_it"):
            meta.pop(key)
        sidecar.write_text(json.dumps(meta))
        resumed = ProbeStream(state, tmp, probed="reference", parent_it=1594)
        resumed.record(state, 1.0)
        assert resumed.flush() is None
        assert read_probes(tmp).t.tolist() == [0.0, 1.0]
        assert "state" not in json.loads(sidecar.read_text())


def test_probe_stream_rejects_mismatch() -> None:
    """A mismatched sidecar or a sidecar-less binary is a hard error."""
    state = _make_state()
    with tempfile.TemporaryDirectory() as tmp:
        stream = ProbeStream(state, tmp)
        stream.record(state, 0.0)
        stream.flush()

        sidecar = Path(tmp) / "probes.json"
        tampered = sidecar.read_text().replace(
            '"it_probes": 1', '"it_probes": 2'
        )
        sidecar.write_text(tampered)
        try:
            ProbeStream(state, tmp)
        except SystemExit as e:
            assert "it_probes" in str(e)
        else:
            raise AssertionError("mismatched sidecar was accepted")

        # A record cut short by a killed run: refused, with the command
        # that cuts the file back to its whole records.
        sidecar.write_text(
            tampered.replace('"it_probes": 2', '"it_probes": 1')
        )
        binary = Path(tmp) / "probes.bin"
        size = binary.stat().st_size
        with open(binary, "ab") as f:
            f.write(b"torn")
        try:
            ProbeStream(state, tmp)
        except SystemExit as e:
            assert f"os.truncate(sys.argv[1], {size})" in str(e), e
        else:
            raise AssertionError("a torn probes.bin was appended to")

        sidecar.unlink()
        try:
            ProbeStream(state, tmp)
        except SystemExit as e:
            assert "sidecar" in str(e)
        else:
            raise AssertionError("sidecar-less probes.bin was accepted")


def test_sidecar_write_is_atomic() -> None:
    """The sidecar path never exists holding a partial write.

    Every rank tests the path while only the main process writes it,
    in ``extensions._stream.open_stream`` for every stream (the
    race, and how often a plain ``open(path, "w")`` loses it: "Atomic
    sidecars" in the ``dnsjax.snapshot_meta`` Design notes).

    Deterministic here: interrupt the encode and require that the
    target path did not appear, which a direct ``open(path, "w")``
    would fail.
    """
    import json as _json

    from dnsjax import snapshot_meta

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "probes.json"
        real_dump = _json.dump

        def exploding_dump(obj, fp, **kw):
            fp.write('{"format_version"')  # a prefix, then die
            raise RuntimeError("interrupted mid-encode")

        snapshot_meta.json.dump = exploding_dump
        try:
            snapshot_meta.write_sidecar_json(target, {"a": 1})
        except RuntimeError:
            pass
        else:
            raise AssertionError("the exploding encoder did not raise")
        finally:
            snapshot_meta.json.dump = real_dump
        assert not target.exists(), (
            "a partial write made the sidecar path exist; a concurrent "
            "rank would read it and fail in json.load"
        )

        # And the completed write lands whole, replacing any leftover.
        snapshot_meta.write_sidecar_json(target, {"format_version": 7})
        assert _json.loads(target.read_text())["format_version"] == 7


def test_probe_stream_non_finite() -> None:
    """The flush scan names the offending mode/component."""
    state = _make_state(nan_mode=(5, 2))
    with tempfile.TemporaryDirectory() as tmp:
        stream = ProbeStream(state, tmp)
        assert stream.record(state, 0.0) is None
        bad = stream.flush()
        assert bad is not None and "non-finite probe value" in bad
        assert "(5,2)" in bad and "u_y" in bad
        # The offending record is on disk for post-mortem.
        assert not np.isfinite(read_probes(tmp).u).all()


# ── Offline: parsing and validation ──────────────────────────────────


def test_parse_mode_pairs() -> None:
    assert parse_mode_pairs(" 0,0; 5, 2 ") == [(0, 0), (5, 2)]
    for bad in ("", "1", "1,2,3", "a,0", "1,-2", "0,0;0,0", "0,0;;1,1"):
        try:
            parse_mode_pairs(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_mode_pairs accepted {bad!r}")


def test_validate_probe_params() -> None:
    """Pairing, range and fixed-dt checks of the ``probes`` section."""
    saved = (probes_params.modes, probes_params.it_probes)
    try:
        validate_parameters()  # the module configuration is valid

        probes_params.it_probes = None  # modes without cadence
        _expect_value_error("set together")

        probes_params.it_probes = 1
        probes_params.modes = "7,0"  # i2 == nz - 1 out of range
        _expect_value_error("out of range")
        probes_params.modes = "0,4"  # i3 == nx // 2 out of range
        _expect_value_error("out of range")

        # Adaptive dt (why: ``dnsjax_lab.extensions._validate_probes``);
        # dt_max set too, so the step-section validation passes and
        # the rejection comes from the probes hook.
        probes_params.modes = "0,0"
        params.step.adaptive = True
        params.step.dt_max = 0.02
        try:
            _expect_value_error("fixed time step")
        finally:
            params.step.adaptive = False
            params.step.dt_max = None
    finally:
        probes_params.modes, probes_params.it_probes = saved


def _expect_value_error(fragment: str) -> None:
    try:
        validate_parameters()
    except ValueError as e:
        assert fragment in str(e), e
    else:
        raise AssertionError(
            f"validate_parameters accepted probe config "
            f"{probes_params.modes!r}/{probes_params.it_probes!r}"
        )


# ── MPI integration ──────────────────────────────────────────────────


def _run_solver(workdir: Path, np_count: int, np1: int, args: list[str]):
    """Launch ``mpirun -np N python -m dnsjax`` in *workdir*."""
    cmd = [
        "mpirun",
        "-np",
        str(np_count),
        sys.executable,
        "-m",
        "dnsjax",
        "--dist.platform",
        "cpu",
        "--dist.np0",
        "1",
        "--dist.np1",
        str(np1),
        "--stop.check_laminarization",
        "False",
        *args,
    ]
    # The forced-host-device XLA_FLAGS of the offline part must not
    # leak into the solver children (mpirun: one real device each).
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    result = run_live(cmd, cwd=workdir, env=env)
    if result.returncode != 0:
        raise AssertionError(
            f"solver run failed ({result.returncode}):\n"
            + "\n".join(result.stdout.splitlines()[-15:])
            + "\n"
            + "\n".join(result.stderr.splitlines()[-15:])
        )


def test_mpi_laminar_probes() -> None:
    """A laminar plane-Poiseuille probe stream, end to end."""
    with tempfile.TemporaryDirectory() as tmp:
        _run_solver(
            Path(tmp),
            np_count=1,
            np1=1,
            args=[
                "--phys.system",
                "plane-poiseuille",
                "--init.start_from_laminar",
                "True",
                "--stop.max_sim_time",
                "0.04",
                "--res.nx",
                "4",
                "--res.nz",
                "4",
                "--res.ny",
                "15",
                "--outs.it_stats",
                "1",
                "--probes.modes",
                "0,0;1,0;0,1",
                "--probes.it_probes",
                "1",
            ],
        )
        data = read_probes(tmp)
        dt = float(data.meta["dt"])
        n_expect = round(0.04 / dt) + 1
        assert data.t.shape[0] == n_expect, data.t
        assert np.allclose(
            data.t, np.arange(n_expect) * dt, rtol=0, atol=1e-12
        )
        # Laminar run: the perturbation (hence every probe) sits at
        # the roundoff floor.
        assert np.abs(data.u).max() < 1e-12

        y, u_s = mean_profile(data)
        assert np.allclose(u_s, 1.0 - y**2, atol=1e-12)
        re = float(data.meta["params"]["phys"]["re"])
        assert abs(re_tau(data) - np.sqrt(2.0 * re)) < 1e-6


def test_mpi_pipe_probes_vs_snapshot() -> None:
    r"""The pipe's ``t = 0`` probe sample equals the IC snapshot's columns.

    The offline conversion tests pin the extractor in isolation; only
    a real run pins that ``__main__`` hands it a state in the solver's
    `$u_\pm$` basis (an unconverted state would read as physical
    here).  The snapshot is an independent second implementation of
    the same boundary crossing, written from the pre-solver physical
    state, so agreement is a cross-check rather than a tautology.

    Agreement is to roundoff, not bit-exact: the snapshot holds the
    physical column as built, while the probe column has been through
    ``to_pm_basis`` and back, and `$u_\theta = -i(u_+-u_-)/2$` cancels
    two *rounded* sums (measured ~1 ulp).  A missing or inverted
    conversion is an `$O(1)$` relative error, far above this.
    """
    from dnsjax.analysis import read_state

    with tempfile.TemporaryDirectory() as tmp:
        _run_solver(
            Path(tmp),
            np_count=1,
            np1=1,
            args=[
                "--phys.system",
                "pipe",
                "--phys.re",
                "100",
                "--stop.max_sim_time",
                "0.02",
                "--res.nz",
                "4",  # axial resolution (public alias of res.nx)
                "--res.ntheta",
                "8",
                "--res.nr",
                "17",
                "--outs.it_stats",
                "1",
                "--probes.modes",
                "0,0;1,0;3,1",
                "--probes.it_probes",
                "1",
            ],
        )
        data = read_probes(tmp)
        assert data.component_labels == ["u_z", "u_r", "u_theta"]
        assert data.t[0] == 0.0
        spec = read_state(
            Path(tmp) / "state00000.tar",
            return_physical=False,
            return_spectral=True,
        ).spectral
        scale = max(float(np.abs(s).max()) for s in spec)
        for k, (i2, i3) in enumerate(data.modes.tolist()):
            for c in range(3):
                assert_allclose(
                    data.u[0, k, c],
                    spec[c][:, i2, i3],
                    rtol=0,
                    atol=1e-12 * scale,
                    err_msg=f"mode ({i2},{i3}) component {c}",
                )


def test_mpi_random_probes_np2() -> None:
    """Two MPI processes probe each shard's modes as in the snapshots."""
    from dnsjax.analysis import read_state

    with tempfile.TemporaryDirectory() as tmp:
        _run_solver(
            Path(tmp),
            np_count=2,
            np1=2,
            args=[
                "--phys.system",
                "plane-poiseuille",
                "--phys.re",
                "100",
                "--stop.max_sim_time",
                "0.02",
                "--res.nx",
                "8",
                "--res.nz",
                "8",
                "--res.ny",
                "17",
                "--outs.it_stats",
                "1",
                # (0,3): i3 = 3 lives on np1-shard 1 (nx_spec = 4).
                "--probes.modes",
                "0,0;1,0;0,3",
                "--probes.it_probes",
                "1",
            ],
        )
        data = read_probes(tmp)
        snapshots = sorted(Path(tmp).glob("state*.tar"))
        assert len(snapshots) == 2, snapshots
        for sample, path in zip((0, -1), snapshots, strict=True):
            spec = read_state(
                path, return_physical=False, return_spectral=True
            ).spectral
            for k, (i2, i3) in enumerate(data.modes.tolist()):
                column = np.stack([c[:, i2, i3] for c in spec])
                # The start leaves the mean alone; the flow moves it.
                if sample or (i2, i3) != (0, 0):
                    assert np.abs(column).max() > 0, f"mode ({i2},{i3})"
                assert_allclose(
                    data.u[sample, k],
                    column,
                    rtol=0,
                    atol=1e-14,
                    err_msg=f"{path.name}, mode ({i2},{i3})",
                )
        assert np.isfinite(re_tau(data))


# ── Runner ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    unit_only = "--unit-only" in sys.argv[1:]
    if not unit_only and shutil.which("mpirun") is None:
        print("mpirun not on PATH; running the offline subset only.")
        unit_only = True

    tests = [
        v
        for k, v in list(globals().items())
        if k.startswith("test_")
        and (not unit_only or not k.startswith("test_mpi_"))
    ]
    for tfun in tests:
        tfun()
        print(f"  PASS  {tfun.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
