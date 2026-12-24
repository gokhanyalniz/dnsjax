"""Resume-lineage tests: snapshot counter, naming, and trajectory policy.

Two layers:

1. **Offline units** (pure Pydantic, no JAX / no ``mpirun``):
   :func:`dnsjax.parameters.trajectory_defining_changes` against
   stored dumps in the public-named representation
   (``recorded_params_dump``) -- identical params yield no change; a
   ``phys``/``geo``/``res`` override is reported; the JAX-setup skip
   field ``res.double_precision`` and non-trajectory sections
   (``step``) are ignored; a stored core-section key this version does
   not define is a hard ``ValueError``, while the execution-only
   ``[solver]`` section is exempt (and dropped wholesale before
   validation, so a snapshot embedding retired solver knobs still
   resumes); no ``[dist]`` field reaches the snapshot layer
   (``dist.max_stall_time`` among them, each field checked against the
   skip list); switching ``geo.grid_type`` (rigged <-> half-CGL) *is* a
   trajectory change; a trajectory-defining extension section (one the
   test registers) is compared alongside; a pre-v6 ``format_version``
   is rejected.  Plus ``run_grid_default_resolution_checks``
   (``update_parameters`` resolves an unset ``geo.grid_type`` from the
   flow spec, on every layer: cylindrical ``"half-cgl"`` under
   ``iterative-cn`` /
   ``"rigged-cgl"`` under cnab2, ``"cgl"`` for Cartesian/annular,
   ``None`` for periodic and ``wall_grid`` runs; a user-set value
   survives layer flips), the replacement of a recorded grid
   (``run_grid_replacement_checks``), the one-line refusal of a non-checkpoint
   ``--init.snapshot`` and of a recorded section nothing registers, and
   an inherited cadence switched off by ``0`` (the docstrings of
   ``run_refusal_message_checks``, ``run_unknown_section_checks`` and
   ``run_off_cadence_checks``).

2. **Subprocess integration** driving ``python -m dnsjax`` (via
   ``mpirun``, one device) end to end in temporary directories,
   asserting:

   - a non-snapshot start saves its IC as ``state00000.tar`` and a final
     ``stateNNNNN.tar`` on termination, each carrying an ``isnap``
     metadata field and an embedded ``_dnsjax_stats.json`` member;
   - a resume with unchanged Physics/Geometry/Resolution **continues**
     the lineage (no IC re-save; numbering picks up at the resumed
     index + 1; ``stop.max_sim_time`` counts from the resumed ``t``)
     -- even with competing ``--init.random_field`` /
     ``--init.start_from_laminar`` flags passed, confirming a provided
     snapshot takes precedence over every in-process init mode;
   - a resume with a changed ``phys.re`` starts a **new trajectory**
     (``t=it=isnap=0``, a fresh ``state00000.tar``, diagnostic on
     stdout) unless ``init.force_resume`` is set, which forces a
     continuation (no fresh ``state00000.tar``);
   - an adaptive-dt run (``step.adaptive``) embeds its live (grown)
     ``dt`` in every snapshot; a resume with no explicit ``--step.dt``
     continues at the adapted value (and keeps adapting), while an
     explicit ``--step.dt`` / ``--step.adaptive False`` override beats
     the snapshot layer -- in both cases the lineage continues
     (``step.*`` is not trajectory-defining);
   - an ``--init.snapshot`` that is not a dnsjax snapshot (a typo'd or
     unrelated path) exits nonzero with a naming diagnostic instead of
     falling through to an in-process init mode.

3. **Carried fields** (the pipe family's ``carry/`` member,
   :mod:`dnsjax.snapshot`): a pipe run's periodic snapshots carry the
   member and name it in their metadata, while the IC snapshot and a
   run with ``outs.snapshot_embed_carry False`` carry none.  The
   JAX-free reader returns the state alone.  A resume from a snapshot
   with the member continues the uninterrupted run to round-off
   (``CARRY_RESTORED_TOL``, "restored").  A resume from the same state
   without it re-derives the fields from the velocity and lands
   measurably off that run (``CARRY_REDERIVED_MIN``).  A resume that
   re-grids re-derives them too, also under ``init.force_resume`` and
   where only the nodes in a ``geo.wall_grid`` file changed.
4. **The ``cnab2`` history** (the same member): on a Cartesian, a pipe
   and a Kolmogorov run, a resume from a snapshot at step 5 lands on the
   uninterrupted run's step 10 to round-off, also with a change of
   ``dt`` pending at the snapshot.  One without the member, or with
   another ``step.implicit_mean_coupling``, says so and starts with
   ``iterative-cn``.

Run as a script::

    uv run python tests/test_resume.py            # unit + integration
    uv run python tests/test_resume.py --unit-only
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile

from _live import report, run_live
from _resume import write_meta_tar

sys.stdout.reconfigure(line_buffering=True)

# ── configuration ────────────────────────────────────────────────────

# A short, low-resolution plane-Couette run from a random IC.  Three
# steps at dt = 0.01 (it_snapshot = 1) produce state00000 (IC),
# state00001/2 (periodic) and a final snapshot.
DT = 0.01
RUN1_ARGS: list[str] = [
    "--phys.system",
    "plane-couette",
    "--phys.re",
    "330",
    "--geo.lx",
    "5",
    "--geo.lz",
    "5",
    "--res.nx",
    "8",
    "--res.ny",
    "16",
    "--res.nz",
    "8",
    "--init.random_field",
    "True",
    "--init.random_amplitude",
    "0.1",
    "--init.random_seed",
    "1",
    "--step.dt",
    str(DT),
    "--outs.it_snapshot",
    "1",
    "--outs.it_stats",
    "1",
    "--stop.max_sim_time",
    "0.03",
    "--stop.check_laminarization",
    "False",
]

_SNAP_RE = re.compile(r"^state(\d+)\.tar$")


# ── a test extension section ─────────────────────────────────────────


class _Example:
    """The model of a test extension section, made on first use.

    All-or-none (``modes`` with ``it_example``), trajectory-defining,
    and switched off by ``it_example = 0``: what the seams under test
    need of a section, with no flow's own.
    """

    model = None


def _example_extension():
    """Register (once) and return the test section ``[example]``."""
    from pydantic import BaseModel

    from dnsjax.extensions import ParamExtension, register_extension

    if _Example.model is None:

        class ExampleSection(BaseModel):
            modes: str | None = None
            it_example: int | None = None

        _Example.model = ExampleSection

    def validate(values, params) -> None:
        if (values.modes is None) != (values.it_example is None):
            raise ValueError("example.modes and it_example go together")

    return register_extension(
        ParamExtension(
            name="example",
            model=_Example.model,
            relevant=lambda system: True,
            summary="A test section.",
            validate=validate,
            trajectory_defining=True,
            off_cadences=("it_example",),
            reset_when_off=True,
            configured=lambda values: values.modes is not None,
        )
    )


# A short pipe run for the carried-field checks: ten steps from a
# random IC, a snapshot every five.
PIPE_ARGS: list[str] = [
    "--phys.system",
    "pipe",
    "--phys.re",
    "1800",
    "--geo.lz",
    "5",
    "--res.nz",
    "8",
    "--res.nr",
    "17",
    "--res.ntheta",
    "8",
    "--init.random_field",
    "True",
    "--init.random_amplitude",
    "0.1",
    "--init.random_seed",
    "1",
    "--step.dt",
    str(DT),
    "--outs.it_snapshot",
    "5",
    "--outs.it_stats",
    "5",
    "--stop.check_laminarization",
    "False",
]
# Resumed-vs-uninterrupted relative difference of the final state:
# with the member it is the u_pm <-> physical round trip of a resume,
# without it the re-derivation's truncation-sized step.  Measured at
# this configuration: 2e-15 to 3e-15 with the member, 2.9e-4 without;
# each bound sits more than two decades from both.
CARRY_RESTORED_TOL = 1e-12
CARRY_REDERIVED_MIN = 1e-6
# The same for a ``cnab2`` resume that starts with ``iterative-cn``: the
# schemes differ over one step by 2.6e-7 on plane Couette.
HISTORY_DECLINED_MIN = 1e-9

# The ``cnab2`` history: per flow, ten steps from a random IC with a
# snapshot at the fifth, and the fields its ``carry/`` member names.
# Couette adapts ``dt`` at every step, so the ratio of the first resumed
# step to the stored one is not 1.
_HISTORY = [f"previous_nonlinear_{i}" for i in range(3)]
HISTORY_ARGS: list[str] = [
    *("--step.scheme", "cnab2"),
    *("--step.dt", str(DT)),
    *("--init.random_amplitude", "0.1"),
    *("--init.random_seed", "1"),
    *("--outs.it_snapshot", "5"),
    *("--stop.check_laminarization", "False"),
]
HISTORY_FLOWS: dict[str, tuple[list[str], list[str]]] = {
    "plane-couette": (
        [
            *("--phys.re", "400", "--res.nx", "8"),
            *("--res.ny", "17", "--res.nz", "8"),
            *("--step.adaptive", "True", "--step.dt_max", "0.1"),
            *("--step.cfl_cadence", "1", "--step.dt_threshold", "0"),
            *("--step.dt_max_change", "1.05"),
        ],
        _HISTORY,
    ),
    "pipe": (
        [
            *("--phys.re", "1800", "--geo.lz", "5", "--res.nz", "8"),
            *("--res.nr", "17", "--res.ntheta", "8"),
        ],
        ["d_phi", "d_omega", *_HISTORY],
    ),
    "kolmogorov": (
        [
            *("--phys.re", "50", "--res.nx", "8"),
            *("--res.ny", "8", "--res.nz", "8"),
        ],
        _HISTORY,
    ),
}


# ── unit test ────────────────────────────────────────────────────────


def run_unit_checks() -> str | None:
    """Offline units of the resume comparison and the section skips.

    Stored dumps are built with ``recorded_params_dump`` (the module
    docstring), so these units exercise the internalize-on-compare path.
    """
    from dnsjax.param_surface import recorded_params_dump
    from dnsjax.parameters import params, trajectory_defining_changes

    name = "trajectory_defining_changes"
    snap = recorded_params_dump(params)  # baseline == current params

    try:
        # Identical params -> a continuation (no changes).
        assert trajectory_defining_changes(snap) == [], "identical"

        # A phys / geo / res override is detected and reported.
        for section, key in (("phys", "re"), ("geo", "lx"), ("res", "ny")):
            model = getattr(params, section)
            old = getattr(model, key)
            setattr(model, key, old + 1)
            changes = trajectory_defining_changes(snap)
            setattr(model, key, old)
            assert any(c.startswith(f"{section}.{key}:") for c in changes), (
                section,
                key,
                changes,
            )

        # res.double_precision is a JAX-setup skip field -> not a change.
        old_dp = params.res.double_precision
        params.res.double_precision = not old_dp
        changes = trajectory_defining_changes(snap)
        params.res.double_precision = old_dp
        assert changes == [], ("double_precision", changes)

        # A non-trajectory section (step) is ignored entirely -- incl.
        # the adaptive-dt knobs, so a resumed run may adapt onward.
        old_dt = params.step.dt
        params.step.dt = old_dt + 1
        changes = trajectory_defining_changes(snap)
        params.step.dt = old_dt
        assert changes == [], ("step.dt", changes)
        old_ad = params.step.adaptive
        params.step.adaptive = not old_ad
        changes = trajectory_defining_changes(snap)
        params.step.adaptive = old_ad
        assert changes == [], ("step.adaptive", changes)

        # A stored core-section key this version does not define is a
        # hard error (why: the ``trajectory_defining_changes`` docstring).
        snap_unknown = recorded_params_dump(params)
        snap_unknown["geo"]["no_such_field"] = 0
        try:
            trajectory_defining_changes(snap_unknown)
        except ValueError as exc:
            assert "geo.no_such_field" in str(exc), exc
        else:
            raise AssertionError("unknown stored geo key did not raise")

        # Switching geo.grid_type (rigged <-> half-CGL) *is* a
        # trajectory change (the radial grid differs).
        old_gt = params.geo.grid_type
        params.geo.grid_type = "half-cgl"
        changes = trajectory_defining_changes(snap)
        params.geo.grid_type = old_gt
        assert any(c.startswith("geo.grid_type:") for c in changes), (
            "grid_type change",
            changes,
        )

        # A trajectory-defining extension section: turning it on over
        # a snapshot without it is a trajectory change; a stored
        # section matching the live singleton is not.  A dump records
        # a section only while it is configured (in use).
        example = _example_extension()
        snap = recorded_params_dump(params)
        assert "example" not in snap, (
            "unconfigured section recorded",
            snap.get("example"),
        )
        example.values.modes = "1,1"
        changes = trajectory_defining_changes(snap)
        assert any(c.startswith("example.modes:") for c in changes), (
            "extension change",
            changes,
        )
        snap_on = recorded_params_dump(params)
        recorded = {"modes": "1,1", "it_example": None}
        assert snap_on.get("example") == recorded, (
            "configured section not recorded",
            snap_on.get("example"),
        )
        changes = trajectory_defining_changes(snap_on)
        example.values = example.model()
        assert changes == [], ("extension match", changes)

        # Retired solver params (a backend name and its knobs) must still
        # resume: ``read_snapshot_params`` drops the section (module
        # docstring).  A stored extension section comes back as an
        # extension overlay; with nothing configured, none was recorded
        # and none comes back.
        import io
        import json
        import tarfile
        import tempfile
        from pathlib import Path

        from dnsjax.parameters import read_snapshot_params
        from dnsjax.snapshot_meta import META_MEMBER

        stored = recorded_params_dump(params)
        stored["solver"] = {
            "backend": "some-retired-backend",
            "retired_knob": 8,
        }
        # A stall watch the writing run had on: the launch's own, never
        # passed on, like every [dist] field.
        stored["dist"]["max_stall_time"] = "PT1H"
        payload = json.dumps(
            {"format_version": 6, "system": "plane-couette", "params": stored}
        ).encode()
        with tempfile.NamedTemporaryFile(suffix=".tar") as fh:
            with tarfile.open(fh.name, "w") as tf:
                info = tarfile.TarInfo(META_MEMBER)
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            snap = read_snapshot_params(Path(fh.name))
        assert snap is not None, "stored snapshot params unreadable"
        loaded, ext_overlays = snap
        assert loaded.solver.backend == "banded", (
            "retired solver params inherited",
            loaded.solver,
        )
        assert loaded.dist.model_fields_set == set(), (
            "[dist] fields inherited",
            loaded.dist.model_fields_set,
        )
        from dnsjax.parameters import _SNAPSHOT_SKIP_FIELDS, Distribution

        unskipped = [
            name
            for name in Distribution.model_fields
            if ("dist", name) not in _SNAPSHOT_SKIP_FIELDS
        ]
        assert not unskipped, ("[dist] fields a resume inherits", unskipped)
        from dnsjax.extensions import extension_metadata

        assert extension_metadata("plane-couette") == {}, (
            "unconfigured sections recorded",
            extension_metadata("plane-couette"),
        )
        assert ext_overlays == {}, ("overlay of nothing", ext_overlays)
        example.values.modes = "1,1"
        try:
            assert set(extension_metadata("plane-couette")) == {"example"}, (
                "configured section not recorded",
                extension_metadata("plane-couette"),
            )
        finally:
            example.values = example.model()

        # A pre-v6 snapshot (v5: the decoupled u_pm / spin component
        # basis; v4: the old on-disk array layout) is rejected outright
        # at the metadata read.
        for old in (5, 4):
            payload_old = json.dumps(
                {"format_version": old, "params": stored}
            ).encode()
            with tempfile.NamedTemporaryFile(suffix=".tar") as fh:
                with tarfile.open(fh.name, "w") as tf:
                    info = tarfile.TarInfo(META_MEMBER)
                    info.size = len(payload_old)
                    tf.addfile(info, io.BytesIO(payload_old))
                try:
                    read_snapshot_params(Path(fh.name))
                except ValueError as exc:
                    assert "format_version" in str(exc), exc
                else:
                    raise AssertionError(f"format_version {old} was accepted")
    except AssertionError as exc:
        print(f"  FAIL  {name}: {exc}")
        return str(exc)

    print(f"  PASS  {name}")
    return None


def _restore_params(saved_dump: dict, saved_user_set: set) -> None:
    """Restore the core parameters and ``_user_set_fields``."""
    import dnsjax.parameters as P

    for section, values in saved_dump.items():
        model = getattr(P.params, section)
        for key, value in values.items():
            setattr(model, key, value)
    P._user_set_fields.clear()
    P._user_set_fields.update(saved_user_set)


def run_grid_default_resolution_checks() -> str | None:
    """Offline unit: scheme-dependent ``geo.grid_type`` resolution."""
    import dnsjax.parameters as P
    from dnsjax.parameters import Parameters, params, update_parameters

    name = "grid_type default resolution"
    saved_dump = params.model_dump(mode="json")
    saved_user_set = set(P._user_set_fields)

    def resolve(**layers) -> str | None:
        update_parameters(Parameters(**layers))
        return params.geo.grid_type

    try:
        # Cylindrical + iterative-cn (the defaults) -> half-CGL.
        P._user_set_fields.discard(("geo", "grid_type"))
        got = resolve(phys={"system": "pipe"}, step={"scheme": "iterative-cn"})
        assert got == "half-cgl", ("pipe + iterative-cn", got)

        # A later cnab2 layer re-resolves to rigged, and back.
        got = resolve(step={"scheme": "cnab2"})
        assert got == "rigged-cgl", ("pipe + cnab2", got)
        got = resolve(step={"scheme": "iterative-cn"})
        assert got == "half-cgl", ("pipe + iterative-cn again", got)

        # Cartesian / annular -> full CGL under either scheme.
        got = resolve(phys={"system": "plane-couette"})
        assert got == "cgl", ("cartesian", got)
        got = resolve(
            phys={"system": "taylor-couette", "re1": 100.0, "re2": 0.0},
            geo={"eta": 0.5},
        )
        assert got == "cgl", ("annular", got)

        # A user-set value survives system / scheme flips.
        got = resolve(phys={"system": "pipe"}, geo={"grid_type": "half-tanh"})
        assert got == "half-tanh", ("user-set", got)
        got = resolve(step={"scheme": "cnab2"})
        assert got == "half-tanh", ("user-set survives", got)

        # Periodic systems stay None.
        P._user_set_fields.discard(("geo", "grid_type"))
        params.geo.grid_type = None
        got = resolve(phys={"system": "kolmogorov"})
        assert got is None, ("periodic", got)

        # A custom wall_grid keeps grid_type unset (in particular, no
        # spurious "cannot set both" from an earlier resolution).
        got = resolve(
            phys={"system": "plane-couette"}, step={"scheme": "cnab2"}
        )
        assert got == "cgl", ("pre-wall_grid", got)
        with tempfile.NamedTemporaryFile(suffix=".txt") as fh:
            got = resolve(geo={"wall_grid": fh.name})
            assert got is None, ("wall_grid", got)

            # The two choices replace each other from layer to layer, as
            # any other value does; within one layer they conflict.
            got = resolve(geo={"grid_type": "tanh"})
            assert (got, params.geo.wall_grid) == ("tanh", None), (
                "grid_type over wall_grid",
                got,
                params.geo.wall_grid,
            )
            got = resolve(geo={"wall_grid": fh.name})
            assert (got, str(params.geo.wall_grid)) == (None, fh.name), (
                "wall_grid over grid_type",
                got,
                params.geo.wall_grid,
            )
            try:
                resolve(geo={"wall_grid": fh.name, "grid_type": "cgl"})
            except ValueError:
                pass
            else:
                raise AssertionError("both in one layer accepted")
    except AssertionError as exc:
        print(f"  FAIL  {name}: {exc}")
        return str(exc)
    finally:
        _restore_params(saved_dump, saved_user_set)

    print(f"  PASS  {name}")
    return None


def run_grid_replacement_checks() -> str | None:
    """Offline unit: a resume replaces the recorded wall-normal grid.

    A named grid by a ``geo.wall_grid`` file and a file by a named grid
    (:func:`dnsjax.parameters.update_parameters`), the recorded file
    being gone.  Each is reported as a change of trajectory.  A recorded
    file that is gone and not replaced is still refused.
    """
    from pathlib import Path

    import dnsjax.parameters as P
    from dnsjax.bootstrap import resolve_parameters
    from dnsjax.param_surface import recorded_params_dump
    from dnsjax.parameters import params, trajectory_defining_changes

    name = "recorded grid replaced"
    saved = params.model_dump()
    saved_user_set = set(P._user_set_fields)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            nodes, gone = Path(tmp) / "nodes.txt", Path(tmp) / "gone.txt"
            nodes.touch()
            P.update_parameters(P.Parameters(phys={"system": "plane-couette"}))
            base = recorded_params_dump(params)

            def resume(recorded: dict, *flags: str) -> list[str]:
                _restore_params(saved, saved_user_set)
                stored = base | {"geo": base["geo"] | recorded}
                path = Path(tmp) / "state.tar"
                meta = {"format_version": 6, "system": "plane-couette"}
                write_meta_tar(path, meta | {"params": stored})
                resolve_parameters(
                    ["--init.snapshot", str(path), *flags], toml_path=False
                )
                return trajectory_defining_changes(stored)

            by_name = {"grid_type": "cgl", "wall_grid": None}
            by_file = {"grid_type": None, "wall_grid": str(gone)}
            both = ["geo.grid_type", "geo.wall_grid"]
            for recorded, flags, want in (
                (by_name, ("--geo.wall_grid", str(nodes)), (None, nodes)),
                (by_file, ("--geo.grid_type", "tanh"), ("tanh", None)),
            ):
                changes = resume(recorded, *flags)
                got = params.geo.grid_type, params.geo.wall_grid
                assert got == want, (flags, got)
                assert [c.split(":")[0] for c in changes] == both, changes
            try:
                resume(by_file)
            except FileNotFoundError as exc:
                assert str(gone) in str(exc), exc
            else:
                raise AssertionError("a missing grid file accepted")
    except (AssertionError, SystemExit) as exc:
        print(f"  FAIL  {name}: {exc}")
        return str(exc)
    finally:
        _restore_params(saved, saved_user_set)

    print(f"  PASS  {name}")
    return None


def run_refusal_message_checks() -> str | None:
    """Offline unit: a non-checkpoint ``--init.snapshot`` fails in one line.

    A reduced-resolution snapshot (a ``lowres`` entry) or an output of
    another kind (a ``kind``), with no layer naming the system -- the
    ordinary resume -- is refused while the run context is peeked,
    before any layer is read: one ``<prog>: error:`` line naming the
    file, not a traceback, under the solver's name or another entry
    point's own.
    """
    from pathlib import Path

    from dnsjax.bootstrap import resolve_parameters
    from dnsjax.param_surface import recorded_params_dump
    from dnsjax.parameters import params

    name = "non-checkpoint refusal"
    base = {
        "format_version": 6,
        "system": "plane-couette",
        "params": recorded_params_dump(params),
    }
    cases = {
        "lowres": {"lowres": {"field": "state", "source_res": {}}},
        "cube": {"kind": "example_cube"},
    }
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for label, extra in cases.items():
                path = Path(tmp) / f"{label}.tar"
                write_meta_tar(path, base | extra)
                for prog in ("dnsjax", "dnsjax-plugin"):
                    try:
                        resolve_parameters(
                            ["--init.snapshot", str(path)],
                            toml_path=False,
                            prog=prog,
                        )
                    except SystemExit as exc:
                        msg = str(exc.code)
                    except ValueError as exc:
                        raise AssertionError(
                            f"{label}: uncaught ValueError: {exc}"
                        ) from None
                    else:
                        raise AssertionError(f"{label}: accepted")
                    assert msg.startswith(f"{prog}: error: "), (label, msg)
                    assert str(path) in msg and "\n" not in msg, msg
    except AssertionError as exc:
        print(f"  FAIL  {name}: {exc}")
        return str(exc)

    print(f"  PASS  {name}")
    return None


def run_unknown_section_checks() -> str | None:
    """Offline unit: a recorded section nothing registers refuses the resume.

    The section is a plugin's this installation lacks (why that refuses:
    :func:`dnsjax.parameters.unregistered_sections`).  The resume
    refuses in one ``<prog>: error:`` line naming the section and the
    way out, under the solver's name or another entry point's own; with
    ``init.force_resume`` it goes on without the section, which the
    resolved setup reports for the banner.  The override follows the
    layers' precedence: a ``parameters.toml`` setting it is overruled
    by ``--init.force_resume False`` on the command line.  An override
    recorded in the snapshot is not inherited.  A stored
    key of a registered section that this version's model lacks (a
    newer plugin wrote it) is refused in the same one-line form.
    """
    from pathlib import Path

    import dnsjax.parameters as P
    from dnsjax.bootstrap import resolve_parameters
    from dnsjax.extensions import reset_extensions
    from dnsjax.param_surface import recorded_params_dump
    from dnsjax.parameters import params

    name = "unknown recorded section"
    saved = params.model_dump()
    saved_user_set = set(P._user_set_fields)
    stored = recorded_params_dump(params) | {"plugsec": {"level": 1}}
    meta = {"format_version": 6, "system": "plane-couette", "params": stored}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plugged.tar"
            write_meta_tar(path, meta)
            for prog in ("dnsjax", "dnsjax-plugin"):
                try:
                    resolve_parameters(
                        ["--init.snapshot", str(path)],
                        toml_path=False,
                        prog=prog,
                    )
                except SystemExit as exc:
                    msg = str(exc.code)
                else:
                    raise AssertionError(f"{prog}: accepted the section")
                assert msg.startswith(f"{prog}: error: "), msg
                assert "[plugsec]" in msg and "init.force_resume" in msg, msg
                assert str(path) in msg and "\n" not in msg, msg
            setup = resolve_parameters(
                ["--init.snapshot", str(path), "--init.force_resume", "True"],
                toml_path=False,
            )
            assert setup.ignored_sections == ("plugsec",), setup

            # Precedence: the TOML says force, the CLI says not.
            toml = Path(tmp) / "parameters.toml"
            toml.write_text("[init]\nforce_resume = true\n")
            try:
                resolve_parameters(
                    [
                        "--init.snapshot",
                        str(path),
                        "--init.force_resume",
                        "False",
                    ],
                    toml_path=toml,
                )
            except SystemExit as exc:
                assert "[plugsec]" in str(exc.code), exc.code
            else:
                raise AssertionError("CLI force_resume False overruled")
            setup = resolve_parameters(
                ["--init.snapshot", str(path)], toml_path=toml
            )
            assert setup.ignored_sections == ("plugsec",), ("TOML", setup)

            # A snapshot written by a forced resume forces none itself.
            _restore_params(saved, saved_user_set)
            forced = Path(tmp) / "forced.tar"
            init = stored["init"] | {
                "force_resume": True,
                "snapshot": "elsewhere.tar",
            }
            core = stored | {"init": init}
            write_meta_tar(forced, meta | {"params": core})
            try:
                resolve_parameters(
                    ["--init.snapshot", str(forced)], toml_path=False
                )
            except SystemExit as exc:
                assert "[plugsec]" in str(exc.code), exc.code
            else:
                raise AssertionError("a recorded force_resume was inherited")
            del core["plugsec"]
            _restore_params(saved, saved_user_set)
            write_meta_tar(forced, meta | {"params": core})
            resolve_parameters(
                ["--init.snapshot", str(forced)], toml_path=False
            )
            assert params.init.force_resume is False, params.init
            assert str(params.init.snapshot) == str(forced), params.init

            # A stored key the registered section's model lacks.
            example = _example_extension()
            skewed = Path(tmp) / "skewed.tar"
            write_meta_tar(
                skewed,
                meta
                | {
                    "params": recorded_params_dump(params)
                    | {
                        "example": {
                            "modes": "1,1",
                            "it_example": 1,
                            "bogus": 1,
                        }
                    }
                },
            )
            try:
                resolve_parameters(
                    ["--init.snapshot", str(skewed)], toml_path=False
                )
            except SystemExit as exc:
                msg = str(exc.code)
                assert msg.startswith("dnsjax: error: "), msg
                assert "example.bogus" in msg and "\n" not in msg, msg
            else:
                raise AssertionError("a key the model lacks was accepted")
            del example
    except AssertionError as exc:
        print(f"  FAIL  {name}: {exc}")
        return str(exc)
    finally:
        _restore_params(saved, saved_user_set)
        reset_extensions()

    print(f"  PASS  {name}")
    return None


def run_off_cadence_checks() -> str | None:
    """Offline unit: an inherited cadence switches off at ``0``.

    A layer cannot unset a field -- the merges drop a ``None`` -- so a
    cadence the snapshot layer set survives ``--x.it_y None``, which is
    asserted here as the reason ``0`` exists.  ``0`` turns it back into
    unset (:data:`dnsjax.parameters.OFF_CADENCES`), the recorded dump
    then says unset, and a configured all-or-none extension section
    whose cadence is ``0`` returns to its defaults instead of failing
    its "set together" check on what it inherited.
    """
    import dnsjax.parameters as P
    from dnsjax.bootstrap import resolve_parameters
    from dnsjax.extensions import reset_extensions
    from dnsjax.param_surface import recorded_params_dump
    from dnsjax.parameters import params

    name = "off cadences"
    saved = params.model_dump()
    saved_user_set = set(P._user_set_fields)
    stored = recorded_params_dump(params)
    stored["outs"] |= {"it_stats": 10, "it_snapshot": 10}
    stored["lowres"] = {"it_lowres": 10}
    example = _example_extension()
    configured = dict(stored, example={"modes": "1,1", "it_example": 5})
    meta = {"format_version": 6, "system": "plane-couette"}

    def resolve(path, *cli: str) -> None:
        resolve_parameters(
            ["--init.snapshot", str(path), *cli], toml_path=False
        )

    try:
        with tempfile.TemporaryDirectory() as tmp:
            from pathlib import Path

            plain = Path(tmp) / "plain.tar"
            write_meta_tar(plain, meta | {"params": stored})
            resolve(plain, "--outs.it_stats", "None")
            assert params.outs.it_stats == 10, ("None unset", params.outs)

            resolve(plain, "--outs.it_stats", "0", "--lowres.it_lowres", "0")
            assert params.outs.it_stats is None, params.outs
            assert params.outs.it_snapshot == 10, params.outs
            assert params.lowres.it_lowres is None, params.lowres
            dump = recorded_params_dump(params)
            assert dump["outs"]["it_stats"] is None, dump["outs"]
            assert dump["lowres"]["it_lowres"] is None, dump["lowres"]

            forced = Path(tmp) / "forced.tar"
            write_meta_tar(forced, meta | {"params": configured})
            resolve(forced, "--example.it_example", "0")
            fresh = example.model()
            assert example.values == fresh, ("not reset", example.values)
            dump = recorded_params_dump(params)
            assert "example" not in dump, (
                "switched-off section recorded",
                dump.get("example"),
            )
    except AssertionError as exc:
        print(f"  FAIL  {name}: {exc}")
        return str(exc)
    finally:
        _restore_params(saved, saved_user_set)
        reset_extensions()

    print(f"  PASS  {name}")
    return None


def _snap_indices(workdir: str) -> list[int]:
    """Sorted ``isnap`` indices of the ``stateNNNNN.tar`` files in dir."""
    out = []
    for fname in os.listdir(workdir):
        m = _SNAP_RE.match(fname)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


# The mpirun integration children's JAX backend (--dist.platform).
_PLATFORM = "cpu"


def _run_dnsjax(
    workdir: str, extra_args: list[str], timeout: float
) -> subprocess.CompletedProcess:
    """Run ``mpirun -np 1 python -m dnsjax <extra>`` with cwd *workdir*."""
    cmd = [
        "mpirun",
        "-np",
        "1",
        sys.executable,
        "-m",
        "dnsjax",
        "--dist.platform",
        _PLATFORM,
        "--dist.np0",
        "1",
        "--dist.np1",
        "1",
        *extra_args,
    ]
    return run_live(cmd, timeout=timeout, cwd=workdir)


def _fail(stage: str, res: subprocess.CompletedProcess) -> str:
    """Print the failure detail; return the one-line summary reason."""
    reason = f"{stage} exit {res.returncode}"
    print(f"  FAIL  integration: {reason}")
    print(res.stdout[-2000:] if res.stdout else "(no stdout)")
    print(res.stderr[-2000:] if res.stderr else "(no stderr)")
    return reason


def run_integration(timeout: float) -> str | None:
    """End-to-end snapshot-lineage and resume-policy checks."""
    from dnsjax.snapshot_meta import read_snapshot_meta, read_snapshot_stats

    # Reuse the smokes' "clean integration" check for run 1.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _smoke import check_run

    name = "resume lineage"
    base = tempfile.mkdtemp(prefix="resume_")
    work1 = os.path.join(base, "run1")
    work_new = os.path.join(base, "new_traj")
    work_force = os.path.join(base, "force")
    for d in (work1, work_new, work_force):
        os.makedirs(d)

    try:
        # --- Run 1: fresh start from a random IC ---------------------
        r1 = _run_dnsjax(work1, RUN1_ARGS, timeout)
        if r1.returncode != 0:
            return _fail("run1", r1)
        check_run(r1.stdout, "run1", 0.03, 0.01)  # raises on a bad run

        idx1 = _snap_indices(work1)
        assert 0 in idx1, f"IC state00000.tar missing: {idx1}"
        final1 = max(idx1)
        assert final1 >= 1, f"no final snapshot beyond the IC: {idx1}"
        final_path = os.path.abspath(
            os.path.join(work1, f"state{final1:05d}.tar")
        )

        ic_meta = read_snapshot_meta(os.path.join(work1, "state00000.tar"))
        assert ic_meta["isnap"] == 0, ic_meta["isnap"]
        assert ic_meta["t"] == 0.0, ic_meta["t"]
        ic_stats = read_snapshot_stats(os.path.join(work1, "state00000.tar"))
        assert ic_stats, f"IC snapshot has no embedded stats: {ic_stats}"

        final_meta = read_snapshot_meta(final_path)
        assert final_meta["isnap"] == final1, final_meta["isnap"]
        assert final_meta["t"] > 0.0, final_meta["t"]
        assert read_snapshot_stats(final_path), "final snapshot lacks stats"

        # --- Run 2: continuation resume (same params, same dir) ------
        # With the competing in-process init flags (module docstring).
        # ``max_sim_time`` 0.02 from t = 0.03 ends at t = 0.05 (as an
        # absolute stop time it would have ended the run before its
        # first step).
        r2 = _run_dnsjax(
            work1,
            [
                "--init.snapshot",
                final_path,
                "--init.random_field",
                "True",
                "--init.start_from_laminar",
                "True",
                "--outs.it_snapshot",
                "1",
                "--stop.max_sim_time",
                "0.02",
            ],
            timeout,
        )
        if r2.returncode != 0:
            return _fail("run2 (continuation)", r2)
        assert "NEW trajectory" not in r2.stdout, "unexpected new trajectory"
        assert "Resumed from snapshot" in r2.stdout, r2.stdout[-1500:]
        assert "in-process random IC" not in r2.stdout, (
            "snapshot must take precedence over --init.random_field"
        )
        idx2 = _snap_indices(work1)
        assert (final1 + 1) in idx2, (final1, idx2)
        assert max(idx2) > final1, (final1, idx2)
        t_resumed = read_snapshot_meta(
            os.path.join(work1, f"state{max(idx2):05d}.tar")
        )["t"]
        assert abs(t_resumed - 0.05) < 0.5 * DT, (
            "the resume did not run t0 + max_sim_time",
            t_resumed,
        )

        # --- Run 3: changed phys.re -> new trajectory (fresh dir) ----
        r3 = _run_dnsjax(
            work_new,
            [
                "--init.snapshot",
                final_path,
                "--phys.re",
                "660",
                "--outs.it_snapshot",
                "1",
                "--stop.max_sim_time",
                "0.03",
            ],
            timeout,
        )
        if r3.returncode != 0:
            return _fail("run3 (new trajectory)", r3)
        assert "NEW trajectory" in r3.stdout, r3.stdout[-1500:]
        idx3 = _snap_indices(work_new)
        assert 0 in idx3, f"new trajectory must save state00000: {idx3}"
        new_ic = read_snapshot_meta(os.path.join(work_new, "state00000.tar"))
        assert new_ic["t"] == 0.0, new_ic["t"]
        assert new_ic["params"]["phys"]["re"] == 660, new_ic["params"]["phys"][
            "re"
        ]

        # --- Run 4: changed phys.re + force_resume -> continuation ---
        r4 = _run_dnsjax(
            work_force,
            [
                "--init.snapshot",
                final_path,
                "--phys.re",
                "660",
                "--init.force_resume",
                "True",
                "--outs.it_snapshot",
                "1",
                "--stop.max_sim_time",
                "0.02",
            ],
            timeout,
        )
        if r4.returncode != 0:
            return _fail("run4 (force_resume)", r4)
        assert "NEW trajectory" not in r4.stdout, "force_resume reset anyway"
        assert 0 not in _snap_indices(work_force), (
            "force_resume continuation must not save state00000"
        )

        # --- Run 5: adaptive dt -> snapshots embed the live dt -------
        # cfl_cadence 1 + dt_threshold 0 with a tiny CFL grows dt by
        # 1.2x after every step, so the final snapshot must embed an
        # adapted dt > the initial 0.01.
        work_ad = os.path.join(base, "adaptive")
        work_override = os.path.join(base, "override")
        os.makedirs(work_ad)
        os.makedirs(work_override)
        r5 = _run_dnsjax(
            work_ad,
            RUN1_ARGS
            + [
                "--step.adaptive",
                "True",
                "--step.dt_max",
                "0.02",
                "--step.cfl_cadence",
                "1",
                "--step.dt_threshold",
                "0",
            ],
            timeout,
        )
        if r5.returncode != 0:
            return _fail("run5 (adaptive)", r5)
        assert "[adaptive]" in r5.stdout, "no adaptive dt change logged"
        idx5 = _snap_indices(work_ad)
        final5 = max(idx5)
        final5_path = os.path.abspath(
            os.path.join(work_ad, f"state{final5:05d}.tar")
        )
        meta5 = read_snapshot_meta(final5_path)
        ad_dt = meta5["params"]["step"]["dt"]
        assert ad_dt > 0.01, f"live dt not embedded: {ad_dt}"
        assert meta5["params"]["step"]["adaptive"] is True, meta5["params"]

        # --- Run 6: resume with no --step.dt -> continues at the
        # adapted dt (snapshot layer) and keeps adapting -------------
        r6 = _run_dnsjax(
            work_ad,
            [
                "--init.snapshot",
                final5_path,
                "--outs.it_snapshot",
                "1",
                "--stop.max_sim_time",
                "0.07",
            ],
            timeout,
        )
        if r6.returncode != 0:
            return _fail("run6 (adaptive resume)", r6)
        assert "NEW trajectory" not in r6.stdout, "adaptive dt reset lineage"
        assert "Resumed from snapshot" in r6.stdout, r6.stdout[-1500:]
        idx6 = _snap_indices(work_ad)
        assert max(idx6) > final5, (final5, idx6)
        meta6 = read_snapshot_meta(
            os.path.join(work_ad, f"state{max(idx6):05d}.tar")
        )
        assert meta6["params"]["step"]["dt"] >= ad_dt, (
            "resume did not continue at the adapted dt",
            ad_dt,
            meta6["params"]["step"]["dt"],
        )

        # --- Run 7: an explicit --step.dt / --step.adaptive override
        # beats the snapshot layer (still a continuation: step.* is
        # not trajectory-defining) -----------------------------------
        r7 = _run_dnsjax(
            work_override,
            [
                "--init.snapshot",
                final5_path,
                "--step.dt",
                "0.005",
                "--step.adaptive",
                "False",
                "--outs.it_snapshot",
                "1",
                "--stop.max_sim_time",
                "0.07",
            ],
            timeout,
        )
        if r7.returncode != 0:
            return _fail("run7 (dt override)", r7)
        assert "NEW trajectory" not in r7.stdout, "dt override reset lineage"
        assert "[adaptive]" not in r7.stdout, "adaptive off yet controller ran"
        last7 = max(_snap_indices(work_override))
        meta7 = read_snapshot_meta(
            os.path.join(work_override, f"state{last7:05d}.tar")
        )
        assert meta7["params"]["step"]["dt"] == 0.005, meta7["params"]["step"]
        assert meta7["params"]["step"]["adaptive"] is False, meta7["params"][
            "step"
        ]

        # --- Run 8: a file that is not a snapshot --------------------
        # Falling through to an in-process mode would start a run that
        # silently computes something else -- a typo'd path is the
        # common case -- so the competing random_field flag of
        # RUN1_ARGS must not rescue it.
        work_bad = os.path.join(base, "bad_snapshot")
        os.makedirs(work_bad)
        not_a_snapshot = os.path.join(base, "not_a_snapshot.tar")
        with open(not_a_snapshot, "wb") as fh:
            fh.write(b"this is not a tar archive\n")
        r8 = _run_dnsjax(
            work_bad,
            RUN1_ARGS + ["--init.snapshot", not_a_snapshot],
            timeout,
        )
        assert r8.returncode != 0, (
            "a non-snapshot --init.snapshot must not start a run"
        )
        assert "is not a dnsjax snapshot file" in r8.stdout, r8.stdout[-1500:]
        assert not _snap_indices(work_bad), (
            f"refused run wrote snapshots: {_snap_indices(work_bad)}"
        )
    except AssertionError as exc:
        print(f"  FAIL  {name}: {exc}")
        return str(exc)
    finally:
        import shutil

        shutil.rmtree(base, ignore_errors=True)

    print(f"  PASS  {name}")
    return None


# ── main ─────────────────────────────────────────────────────────────


def _final_spectral(workdir: str, isnap: int):
    import numpy as np

    from dnsjax.analysis import read_state

    data = read_state(
        os.path.join(workdir, f"state{isnap:05d}.tar"),
        return_physical=False,
        return_spectral=True,
    )
    return np.stack([np.asarray(c) for c in data.spectral])


def run_carry_integration(timeout: float) -> str | None:
    """The pipe family's ``carry/`` member: written, read, resumed."""
    import numpy as np

    from dnsjax.fd import grid_nodes
    from dnsjax.snapshot_meta import read_snapshot_meta, snapshot_carry_offsets

    with tempfile.TemporaryDirectory() as tmp:
        full = os.path.join(tmp, "full")
        bare = os.path.join(tmp, "bare")
        for d in (full, bare):
            os.makedirs(d)
        res = _run_dnsjax(
            full, [*PIPE_ARGS, "--stop.max_sim_time", "0.1"], timeout
        )
        if res.returncode != 0:
            return _fail("carry: uninterrupted run", res)
        res = _run_dnsjax(
            bare,
            [
                *PIPE_ARGS,
                "--stop.max_sim_time",
                "0.1",
                "--outs.snapshot_embed_carry",
                "False",
            ],
            timeout,
        )
        if res.returncode != 0:
            return _fail("carry: knob-off run", res)

        mid = os.path.join(full, "state00001.tar")
        meta = read_snapshot_meta(mid)
        if meta.get("carried") != ["d_phi", "d_omega"]:
            return f"carry: periodic snapshot names {meta.get('carried')}"
        if snapshot_carry_offsets(mid) is None:
            return "carry: periodic snapshot has no carry/ member"
        for label, path in (
            ("IC snapshot", os.path.join(full, "state00000.tar")),
            ("knob-off snapshot", os.path.join(bare, "state00001.tar")),
        ):
            if snapshot_carry_offsets(path) is not None:
                return f"carry: {label} has a carry/ member"
        if _final_spectral(full, 1).shape[0] != 3:
            return "carry: the JAX-free reader returned the carried slots"

        reference = _final_spectral(full, 2)
        diffs = {}
        for tag, src in (("restored", full), ("rederived", bare)):
            work = os.path.join(tmp, f"resume_{tag}")
            os.makedirs(work)
            res = _run_dnsjax(
                work,
                [
                    *PIPE_ARGS,
                    "--init.snapshot",
                    os.path.join(src, "state00001.tar"),
                    "--stop.max_sim_time",
                    "0.05",
                ],
                timeout,
            )
            if res.returncode != 0:
                return _fail(f"carry: {tag} resume", res)
            word = "restored" if tag == "restored" else "re-derived"
            if f"solver-carried fields {word}" not in res.stdout:
                return f"carry: {tag} resume did not report '{word}'"
            final = _final_spectral(work, 2)
            diffs[tag] = float(
                np.linalg.norm(final - reference) / np.linalg.norm(reference)
            )
        print(
            f"  carry: resumed vs uninterrupted, relative "
            f"{diffs['restored']:.2e} with the member, "
            f"{diffs['rederived']:.2e} without"
        )
        if diffs["restored"] > CARRY_RESTORED_TOL:
            return (
                f"carry: restored resume off by {diffs['restored']:.2e} "
                f"> {CARRY_RESTORED_TOL:.0e}"
            )
        if diffs["rederived"] < CARRY_REDERIVED_MIN:
            return (
                f"carry: re-derived resume only {diffs['rederived']:.2e} "
                f"off -- the member is not what makes the difference"
            )

        # Another radial grid, and the same grid in a longer pipe: there
        # the stored fields fit, and only the parameters tell.
        for case, change in (
            ("re-gridded", ["--res.nr", "19"]),
            ("longer", ["--geo.lz", "6", "--init.force_resume", "True"]),
        ):
            work = os.path.join(tmp, case)
            os.makedirs(work)
            args = [*PIPE_ARGS, *change, "--init.snapshot", mid]
            args += ["--stop.max_sim_time", "0.02"]
            res = _run_dnsjax(work, args, timeout)
            if res.returncode != 0:
                return _fail(f"carry: {case} resume", res)
            if "solver-carried fields re-derived" not in res.stdout:
                return f"carry: {case} resume did not re-derive the fields"

        # The nodes of a ``geo.wall_grid`` file moved, its path did not:
        # no parameter changed, so only the grids tell.
        moved = os.path.join(tmp, "moved")
        os.makedirs(moved)
        nodes = grid_nodes("cylindrical", 17, "rigged-cgl")[::-1]
        grid = ["--geo.wall_grid", "nodes.txt"]
        np.savetxt(os.path.join(moved, "nodes.txt"), nodes)
        res = _run_dnsjax(
            moved, [*PIPE_ARGS, *grid, "--stop.max_sim_time", "0.05"], timeout
        )
        if res.returncode != 0:
            return _fail("carry: run on a grid file", res)
        nodes[1:-1] += 0.1 * (nodes[2:] - nodes[1:-1])
        np.savetxt(os.path.join(moved, "nodes.txt"), nodes)
        res = _run_dnsjax(
            moved,
            [
                *PIPE_ARGS,
                *grid,
                "--init.snapshot",
                "state00001.tar",
                "--stop.max_sim_time",
                "0.02",
            ],
            timeout,
        )
        if res.returncode != 0:
            return _fail("carry: resume on moved nodes", res)
        if "solver-carried fields re-derived" not in res.stdout:
            return "carry: fields of other nodes taken over"
    print("  PASS  carried fields: member, reader, resume, regrid")
    return None


def run_history_integration(timeout: float) -> str | None:
    """The ``cnab2`` history in ``carry/``: written, resumed, declined."""
    import numpy as np

    from dnsjax.snapshot_meta import read_snapshot_meta, snapshot_carry_offsets

    restored = "Resume: cnab2 history restored"
    declined = "Resume: no usable cnab2 history"
    with tempfile.TemporaryDirectory() as tmp:

        def run(name: str, args: list[str]):
            work = os.path.join(tmp, name)
            os.makedirs(work)
            return work, _run_dnsjax(work, args, timeout)

        def off(work: str, reference) -> float:
            """The state at it = 10 against the uninterrupted run's."""
            return float(
                np.linalg.norm(_final_spectral(work, 2) - reference)
                / np.linalg.norm(reference)
            )

        for system, (flow, names) in HISTORY_FLOWS.items():
            args = ["--phys.system", system, *flow, *HISTORY_ARGS]
            # Past it = 10 at the smallest step either run takes.
            args += ["--stop.max_sim_time", "0.2"]
            full, res = run(f"{system}-full", args)
            if res.returncode != 0:
                return _fail(f"history: {system} uninterrupted", res)
            mid = os.path.join(full, "state00001.tar")
            meta = read_snapshot_meta(mid)
            if meta.get("carried") != names:
                return f"history: {system} snapshot names {meta['carried']}"
            pending = meta["previous_dt"] != meta["params"]["step"]["dt"]
            if pending != ("--step.adaptive" in flow):
                return f"history: {system} change of dt pending: {pending}"
            initial = os.path.join(full, "state00000.tar")
            if snapshot_carry_offsets(initial) is not None:
                return f"history: {system} IC snapshot has a carry/ member"
            reference = _final_spectral(full, 2)

            resume = [*args, "--init.snapshot", mid]
            if pending:  # the adapted step, not the flag's
                at = resume.index("--step.dt")
                del resume[at : at + 2]
            work, res = run(f"{system}-resumed", resume)
            if res.returncode != 0:
                return _fail(f"history: {system} resume", res)
            if restored not in res.stdout:
                return f"history: {system} resume did not restore it"
            diff = off(work, reference)
            print(f"  history: {system} resumed vs uninterrupted {diff:.2e}")
            if diff > CARRY_RESTORED_TOL:
                return f"history: {system} resume off by {diff:.2e}"
            if system != "plane-couette":
                continue

            # Without the member, and with one formed under the other
            # split of the coupling: a first step with iterative-cn.
            bare, res = run(
                "bare", [*args, "--outs.snapshot_embed_carry", "False"]
            )
            if res.returncode != 0:
                return _fail("history: knob-off run", res)
            source = os.path.join(bare, "state00001.tar")
            if snapshot_carry_offsets(source) is not None:
                return "history: knob-off snapshot has a carry/ member"
            at = resume.index("--init.snapshot") + 1
            without = [*resume[:at], source, *resume[at + 1 :]]
            other = [*resume, "--step.implicit_mean_coupling", "False"]
            for tag, extra in (("without", without), ("other split", other)):
                work, res = run(tag, extra)
                if res.returncode != 0:
                    return _fail(f"history: resume {tag}", res)
                if declined not in res.stdout or restored in res.stdout:
                    return f"history: resume {tag} did not decline it"
                if tag == "without":
                    diff = off(work, reference)
                    print(f"  history: {system} without it {diff:.2e}")
                    if diff < HISTORY_DECLINED_MIN:
                        return f"history: only {diff:.2e} off without it"
    print("  PASS  cnab2 history: member, resume, declined")
    return None


if __name__ == "__main__":
    from dnsjax.bootstrap import _VALID_PLATFORMS

    parser = argparse.ArgumentParser(description="Resume-lineage tests")
    parser.add_argument(
        "--unit-only",
        action="store_true",
        help="Run only the offline unit (skip the mpirun integration)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Per-run subprocess timeout in seconds",
    )
    parser.add_argument(
        "--dist.platform",
        dest="platform",
        default="cpu",
        choices=_VALID_PLATFORMS,
        help="JAX backend for the mpirun integration children "
        "(default cpu; cuda runs the resume integration on a GPU).",
    )
    cli = parser.parse_args()
    _PLATFORM = cli.platform

    if not cli.unit_only:
        print(
            f"Resume integration on platform '{_PLATFORM}' via "
            "mpirun -np 1; each child prints its own device banner. "
            "(Offline units are device-independent.)",
            flush=True,
        )

    # Each check returns None when it passes, else its one-line reason;
    # ``report`` repeats the failures after the counts (see _live).
    results: list[tuple[str, str | None]] = [
        ("snapshot-meta units", run_unit_checks()),
        ("grid_type default resolution", run_grid_default_resolution_checks()),
        ("recorded grid replaced", run_grid_replacement_checks()),
        ("non-checkpoint refusal", run_refusal_message_checks()),
        ("unknown recorded section", run_unknown_section_checks()),
        ("off cadences", run_off_cadence_checks()),
    ]
    if not cli.unit_only:
        results.append(("resume lineage", run_integration(cli.timeout)))
        results.append(("carried fields", run_carry_integration(cli.timeout)))
        results.append(("cnab2 history", run_history_integration(cli.timeout)))

    failures = [(n, r) for n, r in results if r is not None]
    sys.exit(report(len(results) - len(failures), failures))
