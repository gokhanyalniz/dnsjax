r"""Offline reconstruction of the twin streams (``twin_postprocess``).

``lab/scripts/twin_postprocess.py`` rebuilds a member directory's
streams (its module docstring lists them) from its
``state{isnap}.tar`` / ``state{isnap}_twin.tar`` pairs.  Its whole
claim is that it reproduces what the live driver wrote, so every case
here runs a real ``dnsjax-twin`` member with the streams *on* and the
snapshot cadence set to the stream cadence, then rebuilds it and
compares:

1. Default driving: every stored value of every binary stream and
   every ``twin.dat`` column is **bit-identical** to the live one on a
   shared time grid.  Exact equality, not a tolerance: the same jitted
   diagnostics run on states that round-trip through the snapshot
   bit-exactly.  ``stats.dat`` / ``stats_twin.dat`` come back on the
   same grid although the member recorded none, and the output is a
   member directory with the member's own perturbation provenance.
2. Under a driving constraint ``twin.dat`` (which carries no driving
   column at all) and the binary streams rebuild bit-identically too,
   with **no exempt column**: the constraint reaches the stepper and
   the `$(0,0)$` pressure-work term, but nothing a snapshot cannot give
   back.  So do ``stats.dat`` / ``stats_twin.dat`` but for each state's
   applied force (``-dPds'`` / ``-dPdn'``), which a rebuild infers (the
   script's "What a reconstruction cannot give back"): equal at the
   stepless ``t0`` row, differing at some stepped one.
3. ``twin.e0 = 0``: the partner is an exact copy, so every rebuilt
   value is **exactly** zero -- the determinism guard, and the one
   configuration that also exercises the null-seed sidecar and the
   zero-energy branch of the built-in identity check.
4. ``bin_energies`` on the rebuilt ``twin_yspectra.bin`` reproduces the
   rebuilt ``twin.dat``'s ``E_dU`` / ``E_du1`` / ``E_du2``.
5. Selection (``--recon.stride`` / ``--recon.first`` / ``--recon.last``)
   thins the sample grid and is recorded as the sidecars' cadence.
6. Every refusal fires on a real input: pre-existing output, an output
   directory aliasing the run directory, a directory with no pairs, a
   pair whose halves disagree on ``(t, it)``, a trajectory-defining
   override (``--phys.re``), and an odd ``res.nz``.
7. A single-precision member rebuilds bit-identically as well, its
   built-in identity check passing at a tolerance its own precision
   can meet (the double-precision one would fail every record there).
8. ``mpirun -np 2 --dist.np0 2`` reproduces the single-process streams
   to machine epsilon (1e-12 relative) -- the ``psum`` in
   ``_marginals_replicated`` (whose `$\pm k_z$` fold spans the ``np0``
   axis) and the ``DifferencePressure`` pytree argument, neither of
   which a single-process run can exercise.  Skipped under
   ``--unit-only`` or without ``mpirun``.
9. ``twin_member_check.py``'s consistency section passes on the live
   members in both precisions, each to its own tolerance, and fails on
   one altered spectrum value; a stream without a record is a failed
   check of its name; missing snapshot pairs fail the member, and are a
   note under ``--no-states``.
10. A member without ``twin.json`` rebuilds with its provenance (seed,
   ``e0``, the perturbation shape) recorded ``null``.

Usage::

    uv run python lab/tests/test_twin_postprocess.py
    uv run python lab/tests/test_twin_postprocess.py --unit-only
"""

from __future__ import annotations

import contextlib
import io
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

# Single-device in-process setup: used only to *write* the parent
# snapshots the driver subprocesses start from (the bootstrap
# contract -- params final and JAX configured before any geometry
# import).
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

NX, NY, NZ = 8, 17, 8

update_parameters(
    Parameters(
        phys={"system": "plane-poiseuille", "re": 400.0},
        geo={"lx": 3.141592653589793, "lz": 1.5707963267948966},
        res={
            "nx": NX,
            "ny": NY,
            "nz": NZ,
            "fd_order": 4,
            "double_precision": True,
        },
    )
)
padded_res.set_padded_resolution(params)
configure_jax_platform(platform_from_argv())

import _repo  # noqa: E402 -- also puts the core suite's helpers on sys.path
import numpy as np  # noqa: E402
from _live import run_live  # noqa: E402
from dnsjax_lab.analysis.twin import (  # noqa: E402
    bin_energies,
    integrate_y,
    read_dat,
    read_twin,
    read_twin_ybudget,
    read_twin_yspectra,
    read_twin_yspectra_ref,
)
from dnsjax_lab.analysis.twin.yspectra import record_dtype  # noqa: E402

_SCRIPT = str(_repo.LAB / "scripts" / "twin_postprocess.py")
_SESSION = Path(tempfile.mkdtemp(prefix="twin_postprocess_"))

PARENT_T = 1.0
PARENT_IT = 100
E0 = 1e-6
DT = params.step.dt

#: Written by :func:`_build_parents`; the two differ only in the
#: ``[phys]`` driving knobs their embedded parameter dump records.
PARENT = _SESSION / "parent.tar"
PARENT_DRIVEN = _SESSION / "parent_driven.tar"

#: Shared by the two ``PARENT_DRIVEN`` cases, which ``_member`` caches
#: under one name.  ``it_stats`` is on so the driven member also shows
#: where the applied driving *is* recorded (``stats.dat``);
#: ``x0_planes`` so the plane's reconstruction is exercised too, and
#: because, of this member's flags, it is the one whose ``[recon]``
#: twin has to be passed to match (``_assert_streams_identical``
#: catches a pair of defaults that disagree).
_DRIVEN_ARGS = [
    "--twin.e0",
    str(E0),
    "--twin.bins",
    "True",
    "--twin.x0_planes",
    "True",
    "--outs.it_stats",
    "1",
]

#: Its ``[recon]`` counterpart, for the same member.
_DRIVEN_RECON = ["--recon.x0_planes", "True"]

#: Members built once and reused across the cases below.
_MEMBERS: dict[str, Path] = {}


def _build_parents() -> None:
    """One random state, written under two driving configurations."""
    from dnsjax.ic.random_field import generate_random_state
    from dnsjax.snapshot import save_snapshot

    state = generate_random_state(
        0.1, 0.4, 0.4, 0.14, 1, params.init.random_mean_flow
    )
    save_snapshot(state, PARENT_T, PARENT_IT, PARENT, isnap=0)
    # Direct assignment to the singleton, the ``test_twin_driver``
    # ``[force]`` idiom: ``recorded_params_dump`` reads the live
    # ``params``, and no further ``update_parameters`` pass follows
    # that would re-materialize the flow defaults over it.
    params.phys.driving = "constant_bulk_velocity"
    params.phys.block_mean_spanwise_velocity = True
    save_snapshot(state, PARENT_T, PARENT_IT, PARENT_DRIVEN, isnap=0)
    params.phys.driving = "constant_pressure_gradient"
    params.phys.block_mean_spanwise_velocity = False


def _member(name: str, parent: Path, n_steps: int, extra: list[str]) -> Path:
    """A twin member with snapshots and streams on the same cadence."""
    if name in _MEMBERS:
        return _MEMBERS[name]
    workdir = _SESSION / name
    workdir.mkdir()
    run_live(
        [
            sys.executable,
            "-m",
            "dnsjax_lab.twin",
            "--init.snapshot",
            str(parent),
            "--dist.platform",
            "cpu",
            "--twin.it_energy",
            "1",
            "--twin.it_yspectra",
            "1",
            "--twin.it_ybudget",
            "1",
            "--outs.it_snapshot",
            "1",
            "--outs.snapshot_save_initial",
            "True",
            "--outs.stats_precision",
            "17",
            "--stop.max_sim_time",
            str(n_steps * DT),
            "--stop.check_laminarization",
            "False",
            *extra,
        ],
        cwd=workdir,
        check=True,
        timeout=900,
    )
    _MEMBERS[name] = workdir
    return workdir


def _recon(
    member: Path, args: list[str] | None = None, expect: int = 0, np_count=1
) -> str:
    """Run the reconstruction script; return its combined output."""
    launcher = ["mpirun", "-np", str(np_count)] if np_count > 1 else []
    result = run_live(
        [
            *launcher,
            sys.executable,
            _SCRIPT,
            "--recon.dir",
            str(member),
            "--dist.platform",
            "cpu",
            "--outs.stats_precision",
            "17",
            *(args or []),
        ],
        timeout=900,
    )
    if result.returncode != expect:
        raise AssertionError(
            f"twin_postprocess exited {result.returncode}, expected "
            f"{expect}:\n"
            + "\n".join(result.stdout.splitlines()[-10:])
            + "\n"
            + "\n".join(result.stderr.splitlines()[-10:])
        )
    return result.stdout + result.stderr


def _assert_streams_identical(live: Path, rebuilt: Path) -> None:
    """Every binary stream is equal, value for value, on a shared grid.

    The reference spectra both merged and on their own stream.
    """
    for reader in (
        read_twin_yspectra,
        read_twin_yspectra_ref,
        read_twin_ybudget,
    ):
        a, b = reader(live), reader(rebuilt)
        assert np.array_equal(a.t, b.t), (reader.__name__, a.t, b.t)
        assert set(a.fields) == set(b.fields), set(a.fields) ^ set(b.fields)
        assert np.array_equal(a.y, b.y) and np.array_equal(
            a.y_weights, b.y_weights
        )
        assert np.array_equal(a.kz, b.kz) and np.array_equal(a.kx, b.kx)
        for key in a.fields:
            assert np.array_equal(a[key], b[key]), (
                f"{reader.__name__}: {key} differs, max |d| = "
                f"{np.abs(a[key] - b[key]).max():.3e}"
            )


def test_matches_live_streams() -> None:
    """Bit-identical rebuild of a default-driving member."""
    member = _member("plain", PARENT, 4, ["--twin.e0", str(E0)])
    _recon(member)
    out = member / "recon"
    _assert_streams_identical(member, out)

    live, rebuilt = read_twin(member).energies, read_twin(out).energies
    assert list(live) == list(rebuilt) == ["t", "E_d", "E_ref"], list(rebuilt)
    for key in rebuilt:
        assert np.array_equal(live[key], rebuilt[key]), key
    # 5 pairs: the IC pair plus one per step.
    assert len(rebuilt["t"]) == 5, rebuilt["t"]
    # The per-state streams, which this member never recorded (no
    # ``--outs.it_stats``): the case the script exists for.
    assert not (member / "stats.dat").exists()
    for name in ("stats.dat", "stats_twin.dat"):
        cols = read_dat(out / name)
        assert np.array_equal(cols["t"], rebuilt["t"]), (name, cols["t"])
        assert "E'" in cols, list(cols)
    ref_s = read_dat(out / "stats.dat")
    twin_s = read_dat(out / "stats_twin.dat")
    assert list(ref_s) == list(twin_s), (list(ref_s), list(twin_s))
    assert (ref_s["E'"] != twin_s["E'"]).any()
    # The rebuilt directory is a member directory in its own right.
    assert (out / "twin.json").is_file()
    assert read_twin(out).meta["parent_t"] == PARENT_T
    meta = read_twin_yspectra(out).meta
    # The reference half is a stream of its own, on the pair cadence.
    assert meta["it_yspectra"] == 1 and meta["includes_ref"] is False
    assert read_twin_yspectra_ref(out).meta["it_yspectra_ref"] == 1
    # The perturbation's provenance is the member's, as the live
    # sidecar recorded it -- not whatever the current defaults are.
    live = read_twin_yspectra(member).meta["twin"]
    assert meta["twin"] == live, (meta["twin"], live)


def test_member_without_record() -> None:
    """No ``twin.json``: the provenance is unknown, and says so.

    Not back-filled from the current defaults, which a member recorded
    under other ones did not run with.
    """
    member = _member("plain", PARENT, 4, ["--twin.e0", str(E0)])
    bare = _SESSION / "no_record"
    if bare.exists():
        shutil.rmtree(bare)
    shutil.copytree(
        member,
        bare,
        ignore=shutil.ignore_patterns("recon*", "stride2", "mid", "twin.json"),
    )
    assert "no twin.json" in _recon(bare, ["--recon.last", "1"])
    provenance = read_twin_yspectra(bare / "recon").meta["twin"]
    assert provenance == {
        "seed": None,
        "e0": None,
        "smoothness": None,
        "wall_smoothness": None,
        "wall_confinement": None,
    }, provenance


def test_driven_member_rebuilds_identically() -> None:
    """A member under a driving constraint has no exempt column."""
    member = _member(
        "driven",
        PARENT_DRIVEN,
        4,
        _DRIVEN_ARGS,
    )
    _recon(member, _DRIVEN_RECON)
    out = member / "recon"
    _assert_streams_identical(member, out)

    live, rebuilt = read_twin(member).energies, read_twin(out).energies
    assert list(live) == list(rebuilt), (list(live), list(rebuilt))
    # ``--recon.bins`` unset adopts the member's twin.json.
    assert "E_dU" in rebuilt, list(rebuilt)
    for key in rebuilt:
        assert np.array_equal(live[key], rebuilt[key]), key

    # ``twin.dat`` carries no driving column: the difference of the
    # applied mean-mode force does no work on any y-integrated budget
    # term, so it is not recorded.  Each *state* still carries its own
    # applied force in its own stream, exactly as a solver run does.
    assert not [c for c in live if c.startswith("-dP")], list(live)
    for name in ("stats.dat", "stats_twin.dat"):
        cols = read_dat(member / name)
        assert [c for c in cols if c.startswith("-dP")] == [
            "-dPdn'",
            "-dPds'",
        ], (name, list(cols))

    # Bit-for-bit on every column the pair grid shares with the live
    # cadence but the driving ones, which the rebuild infers at every
    # row and the live stream only at its stepless ``t = t0`` row, so
    # exactly the first row agrees (module docstring, item 2).
    driving = ["-dPdn'", "-dPds'"]
    for name in ("stats.dat", "stats_twin.dat"):
        a = read_dat(member / name)
        b = read_dat(out / name)
        assert list(a) == list(b), (name, list(a), list(b))
        assert np.array_equal(a["t"], b["t"]), (name, a["t"], b["t"])
        for key in a:
            if key in driving:
                continue
            assert np.array_equal(a[key], b[key]), f"{name}: {key}"
        for key in driving:
            assert a[key][0] == b[key][0], (
                f"{name}: {key} disagrees at t0, where both are the "
                "wall-shear inference"
            )
            assert (a[key][1:] != b[key][1:]).any(), (
                f"{name}: {key} matches the live applied force at "
                "every stepped row -- the exemption is vacuous, so "
                "either the rebuild changed or this member is "
                "wall-normal converged"
            )


def test_bin_energies_round_trip() -> None:
    """The rebuilt marginals recover the rebuilt three-bin energies."""
    member = _member(
        "driven",
        PARENT_DRIVEN,
        4,
        _DRIVEN_ARGS,
    )
    out = member / "recon"
    dat = read_twin(out).energies
    assert "E_dU" in dat, list(dat)
    bins = bin_energies(read_twin_yspectra(out))
    for key, value in bins.items():
        np.testing.assert_allclose(value, dat[key], rtol=1e-12)


def test_zero_perturbation_is_exactly_zero() -> None:
    """``twin.e0 = 0``: every rebuilt value is exactly zero."""
    member = _member("zero", PARENT, 2, ["--twin.e0", "0"])
    _recon(member)
    out = member / "recon"
    _assert_streams_identical(member, out)

    dat = read_twin(out).energies
    assert (dat["E_d"] == 0).all(), dat["E_d"]
    assert (dat["E_ref"] > 0).all(), dat["E_ref"]
    ys = read_twin_yspectra(out)
    assert ys.meta["suffixes"] == ["x", "z", "xz00"]  # the default
    for key in ("e_x", "e_z", "e_xz00"):
        assert (ys[key] == 0).all(), key
    assert (ys["r_x"] > 0).any()
    yb = read_twin_ybudget(out)
    for key in yb.fields:
        assert (yb[key] == 0).all(), key
    # ``e0 = 0`` draws no perturbation, so twin.json records no seed.
    assert ys.meta["twin"]["seed"] is None, ys.meta["twin"]


def test_selection_thins_the_grid() -> None:
    """``stride`` / ``first`` / ``last`` select, and set the cadence."""
    member = _member("plain", PARENT, 4, ["--twin.e0", str(E0)])
    full = read_twin_yspectra(member / "recon")

    _recon(member, ["--recon.out", "stride2", "--recon.stride", "2"])
    thin = read_twin_yspectra(member / "stride2")
    assert np.array_equal(thin.t, full.t[::2]), (thin.t, full.t)
    assert thin.meta["it_yspectra"] == 2, thin.meta["it_yspectra"]
    for key in thin.fields:
        assert np.array_equal(thin[key], full[key][::2]), key

    _recon(
        member,
        ["--recon.out", "mid", "--recon.first", "1", "--recon.last", "3"],
    )
    mid = read_twin_yspectra(member / "mid")
    assert np.array_equal(mid.t, full.t[1:4]), (mid.t, full.t)


def test_guards() -> None:
    """Every refusal fires on a real input."""
    member = _member("plain", PARENT, 4, ["--twin.e0", str(E0)])

    # Pre-existing output is refused rather than appended to, and
    # --recon.overwrite replaces it.
    assert "already holds twin.dat" in _recon(member, expect=1)
    before = {
        p.name: p.read_bytes()
        for p in (member / "recon").iterdir()
        if p.suffix in (".dat", ".bin")
    }
    assert "twin.dat" in before and "twin_yspectra.bin" in before
    assert "replacing existing output" in _recon(
        member, ["--recon.overwrite", "True"]
    )
    for name, content in before.items():
        assert (member / "recon" / name).read_bytes() == content, name

    # The run directory itself is never a legal target.
    assert "the run directory itself" in _recon(
        member, ["--recon.out", "."], expect=1
    )

    # A directory with no complete pair.
    empty = _SESSION / "empty"
    empty.mkdir(exist_ok=True)
    result = run_live(
        [sys.executable, _SCRIPT, "--recon.dir", str(empty)], timeout=300
    )
    assert result.returncode == 1, result.returncode
    assert "no complete state*.tar" in result.stdout + result.stderr

    # A pair whose halves sit at different (t, it): a crash between the
    # driver's two writes, not something to difference across.
    broken = _SESSION / "broken"
    if broken.exists():
        shutil.rmtree(broken)
    shutil.copytree(member, broken, ignore=shutil.ignore_patterns("recon*"))
    shutil.copy2(
        broken / "state00003_twin.tar", broken / "state00002_twin.tar"
    )
    result = run_live(
        [sys.executable, _SCRIPT, "--recon.dir", str(broken)], timeout=300
    )
    assert result.returncode == 1, result.returncode
    assert "the pair is inconsistent" in result.stdout + result.stderr

    # A trajectory-defining override is refused rather than applied to
    # states written under another value -- dnsjax-twin's own
    # paired-resume rule.
    assert "differ from what" in _recon(
        member, ["--recon.out", "re", "--phys.re", "500"], expect=1
    )

    # An odd res.nz is refused by the parameter layer (a Fourier axis
    # must be even), which is also what keeps the k_z fold defined --
    # so this script needs no rule of its own.
    assert "must be even" in _recon(
        member, ["--recon.out", "odd", "--res.nz", "7"], expect=1
    )


def test_single_precision_member() -> None:
    """A float32 member rebuilds, and its identity check holds.

    Built from a float32 parent, which only a float32 run can write
    (a precision mismatch with the snapshot is refused), so the parent
    comes from a one-step plain ``dnsjax`` run.
    """
    workdir = _SESSION / "parent_f32"
    workdir.mkdir(exist_ok=True)
    run_live(
        [
            sys.executable,
            "-m",
            "dnsjax",
            "--phys.system",
            "plane-poiseuille",
            "--phys.re",
            "400",
            "--geo.lx",
            str(params.geo.lx),
            "--geo.lz",
            str(params.geo.lz),
            "--res.nx",
            str(NX),
            "--res.ny",
            str(NY),
            "--res.nz",
            str(NZ),
            "--res.fd_order",
            "4",
            "--res.double_precision",
            "False",
            "--init.random_seed",
            "1",
            "--stop.max_sim_time",
            str(DT),
            "--stop.check_laminarization",
            "False",
            "--dist.platform",
            "cpu",
        ],
        cwd=workdir,
        check=True,
        timeout=900,
    )
    member = _member(
        "f32",
        workdir / "state00000.tar",
        3,
        ["--twin.e0", str(E0), "--res.double_precision", "False"],
    )
    out = _recon(member)
    assert "worst energy-identity deviation" in out, out[-500:]
    _assert_streams_identical(member, member / "recon")
    live, rebuilt = (
        read_twin(member).energies,
        read_twin(member / "recon").energies,
    )
    for key in rebuilt:
        assert np.array_equal(live[key], rebuilt[key]), key


def _consistency_failures(member: Path) -> list[str]:
    """The failed lines of ``twin_member_check``'s consistency section."""
    sys.path.insert(0, str(_repo.LAB / "scripts"))
    import twin_member_check as tmc

    report, record = tmc.Report(), tmc.Member(member)
    last = int(record.steps(read_dat(member / "twin.dat")["t"], "")[-1])
    dat = tmc.check_dat(report, record, last)
    assert not report.failures, report.failures
    tmc.check_consistency(report, record, dat)
    tmc.check_solver(report, record, dat)
    return report.failures


def test_member_check() -> None:
    """Sound members of both precisions pass, an altered one does not."""
    for name in ("plain", "f32"):
        # The budget's closure is a statement about resolution, which
        # these members' 17 nodes do not have.
        bad = [
            f
            for f in _consistency_failures(_MEMBERS[name])
            if "balance" not in f
        ]
        assert not bad, (name, bad)

    altered = _SESSION / "altered"
    shutil.copytree(
        _MEMBERS["f32"], altered, ignore=shutil.ignore_patterns("recon*")
    )
    sidecar = read_twin_yspectra(altered).meta
    records = np.fromfile(
        altered / "twin_yspectra.bin",
        dtype=record_dtype(sidecar, "twin_yspectra"),
    )
    records["e_x"][1] *= 1.001
    records.tofile(altered / "twin_yspectra.bin")
    assert len(_consistency_failures(altered)) >= 2


def test_member_check_balance() -> None:
    """The budget must add up to the energy's rate, with its sign.

    The balance of these grids does not close, so the energy of a copy
    is replaced by one that moves at the recorded budget's own sum.
    """
    member = _SESSION / "balanced"
    shutil.copytree(
        _MEMBERS["plain"], member, ignore=shutil.ignore_patterns("recon*")
    )
    data = read_twin_ybudget(member)
    assert data.t.size == 5  # the middle one has two neighbours a side
    rate = sum(
        integrate_y(data, f"{term}_x")[2].sum()
        for term in ("P_U", "P_r", "T_ref", "T_self", "V", "Wp")
    )
    path = member / "twin.dat"
    lines = path.read_text().splitlines()
    column = lines[0].lstrip("#").split().index("E_d")
    for sign, closes in ((1, True), (-1, False)):
        rows = [line.split() for line in lines[1:]]
        for k, row in enumerate(rows):
            row[column] = repr(float(1.0 + sign * rate * k * DT))
        path.write_text(
            "\n".join([lines[0], *(" ".join(row) for row in rows)]) + "\n"
        )
        failed = any("balance" in f for f in _consistency_failures(member))
        assert failed != closes, (sign, failed)


def test_member_check_empty_streams() -> None:
    """A stream without a whole record is a failed check, not a crash."""
    import twin_member_check as tmc

    source = _MEMBERS["plain"]
    streams = sorted(
        p.name
        for p in source.iterdir()
        if p.name.endswith(".dat") or p.suffix == ".bin"
    )
    assert "twin.dat" in streams and "twin_yspectra_ref.bin" in streams
    for name in streams:
        member = _SESSION / "emptied"
        shutil.copytree(
            source, member, ignore=shutil.ignore_patterns("recon*", "np2")
        )
        header = (source / name).read_bytes().split(b"\n")[0] + b"\n"
        (member / name).write_bytes(header if name.endswith(".dat") else b"")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert tmc.main([str(member), "--re-tau", "60"]) == 1, name
        assert re.search(rf"FAIL {name}: no ", out.getvalue()), name
        shutil.rmtree(member)


def test_member_check_without_states() -> None:
    """Missing pairs fail a member, unless its caller expects none."""
    import twin_member_check as tmc

    member = _SESSION / "stateless"
    shutil.copytree(
        _MEMBERS["plain"],
        member,
        ignore=shutil.ignore_patterns("recon*", "np2", "*_twin.tar"),
    )
    for directory, options, failed in (
        (_MEMBERS["plain"], [], False),
        (member, [], True),
        (member, ["--no-states"], False),
    ):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = tmc.main([str(directory), "--re-tau", "60", *options])
        said = out.getvalue()
        assert ("FAIL final pair" in said) == failed, said
        assert ("not judged" in said) == bool(options), said
        # The balance fails on these grids; nothing else does.
        others = [
            line
            for line in said.splitlines()
            if line.startswith("  FAIL") and "balance" not in line
        ]
        assert len(others) == int(failed), said
        assert (code == 1) == ("FAIL" in said), (code, said)


def test_mpi_np2_matches_single_process() -> None:
    """A (2, 1) mesh reproduces the single-process streams."""
    member = _member("plain", PARENT, 4, ["--twin.e0", str(E0)])
    _recon(
        member,
        ["--recon.out", "np2", "--dist.np0", "2"],
        np_count=2,
    )
    single, multi = member / "recon", member / "np2"
    for reader in (read_twin_yspectra, read_twin_ybudget):
        a, b = reader(single), reader(multi)
        assert np.array_equal(a.t, b.t)
        for key in a.fields:
            scale = np.abs(a[key]).max()
            if scale == 0.0:
                assert (b[key] == 0).all(), key
                continue
            assert np.abs(a[key] - b[key]).max() / scale < 1e-12, key
    one, two = read_twin(single).energies, read_twin(multi).energies
    for key in one:
        np.testing.assert_allclose(one[key], two[key], rtol=1e-12, atol=0)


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
    try:
        _build_parents()
        for tfun in tests:
            tfun()
            print(f"  PASS  {tfun.__name__}")
    finally:
        shutil.rmtree(_SESSION, ignore_errors=True)
    print(f"\nAll {len(tests)} tests passed.")
