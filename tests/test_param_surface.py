r"""Flow-spec registry and per-flow parameter-surface tests.

Offline and JAX-free end to end: the registry (``dnsjax.flows.registry``,
its total-field axis included), the spec hooks wired into
``update_parameters`` / ``validate_parameters`` (per-flow defaults
materialization, derive, grid defaults, strict relevance for direct
assignment), and the surface machinery (``dnsjax.param_surface``):
dynamic CLI/TOML models, alias round-trips, strict rejection of
irrelevant parameters, deferred-feature messages, the ``[lowres]``
names, pressure knob and refusals, ``externalize`` /
``internalize_stored`` mapping, the annotated sample-TOML rendering,
and ``--help`` listing every field of the bare and of each flow's
surface.  The entry-point smoke cases additionally shell out
``python -m dnsjax --help`` / ``--help <system>`` / ``--sample-toml``,
and the transient-growth help (no ``mpirun``: help exits at the
parser).

Cases mutate the ``params`` singleton and restore it via ``_reset``,
so ordering is free (the shared pieces: ``tests/_param_surface.py``).
The extension case covers the extension mechanism end to end on a
section of its own: surface split, layering, validation dispatch, and
the metadata dump.  The lab's flows and sections:
``lab/tests/test_param_surface.py``.

Run as a script::

    uv run python tests/test_param_surface.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from _param_surface import check, core_systems, finish
from _param_surface import reset as _reset

sys.stdout.reconfigure(line_buffering=True)


# ── Case A: registry / internal-model coherence (JAX-free) ───────────


def case_coherence() -> None:
    from dnsjax.flow_spec import UNSET, FieldSpec
    from dnsjax.flows import registry as R
    from dnsjax.parameters import Parameters

    check("jax" not in sys.modules, "registry+surface stay JAX-free")

    models = {
        section: field.annotation
        for section, field in Parameters.model_fields.items()
    }
    for section, name in R.GLOBAL_FIELDS:
        check(
            name in models[section].model_fields,
            f"global field exists: {section}.{name}",
        )
    for system, spec in R.SPECS.items():
        for fs in spec.fields:
            check(
                fs.name in models[fs.section].model_fields,
                f"{system}: field exists: {fs.section}.{fs.name}",
            )
        for d in spec.deferred:
            check(
                d.name in models[d.section].model_fields,
                f"{system}: deferred field exists: {d.section}.{d.name}",
            )
        # No public-name collisions within a section (aliases must not
        # shadow another surface field).
        publics: set[tuple[str, str]] = set()
        for fs in spec.fields:
            key = (fs.section, fs.public_name)
            check(
                key not in publics,
                f"{system}: unique public name {key}",
            )
            publics.add(key)
        # A spec re-declares a global field for its default alone.
        for key in set(spec.field_map) & set(R.GLOBAL_FIELDS):
            fs = spec.field_map[key]
            check(
                fs == FieldSpec(*key, default=fs.default)
                and fs.default is not UNSET,
                f"{system}: {key} is global, so listed for its default",
                fs,
            )

    # A field every flow carries unchanged (no alias, default,
    # description or choices of its own) is global: listed per spec
    # instead, the bare --help, which shows the global fields alone,
    # would never show it.
    unchanged_everywhere = sorted(
        f"{section}.{name}"
        for section, model in models.items()
        for name in model.model_fields
        if all(
            spec.field_map.get((section, name)) == FieldSpec(section, name)
            for spec in R.SPECS.values()
        )
    )
    check(
        not unchanged_everywhere,
        "a field every flow carries unchanged is in GLOBAL_FIELDS",
        unchanged_everywhere,
    )


# ── Case A2: the storage-form axis (``FlowSpec.total_field``) ────────


def case_total_field() -> None:
    from dnsjax.analysis._core import TOTAL_FIELD_SYSTEMS
    from dnsjax.flows import registry as R

    check(
        not set(R.total_field_systems) & core_systems(),
        "no core flow is total-field",
        R.total_field_systems,
    )
    check(
        set(TOTAL_FIELD_SYSTEMS) == set(R.total_field_systems),
        "analysis mirrors the registry's total-field set",
        sorted(TOTAL_FIELD_SYSTEMS),
    )
    # The transient-growth scope (shared by scripts/snapshot_perturb.py)
    # is derived from the flag: the walled systems minus the
    # total-field ones -- every walled core flow, in order.  In a
    # subprocess, because importing the driver registers its ``[tg]``
    # section, which would leak into the other cases.
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            "from dnsjax.analysis.transient_growth import "
            "WALL_BOUNDED_TG_SYSTEMS as s; print(','.join(s))",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    core = [x for x in r.stdout.strip().split(",") if x in core_systems()]
    check(
        r.returncode == 0
        and core
        == ["plane-couette", "plane-poiseuille", "pipe", "taylor-couette"],
        "transient-growth scope holds the walled core flows",
        r.stdout.strip() or r.stderr[-300:],
    )


# ── Case B: surface strictness + alias round-trip ────────────────────


def case_surface_strictness() -> None:
    from pydantic import ValidationError

    import dnsjax.param_surface as PS
    from dnsjax.flows.registry import spec_for

    pipe = spec_for("pipe")
    toml_model = PS.build_surface_model(pipe, settings=False)

    # Aliased names parse; internal names for aliased fields do not.
    v = toml_model.model_validate(
        {"res": {"nz": 512, "nr": 48, "ntheta": 96}, "geo": {"lz": 200.0}}
    )
    core = PS.internalize(v.model_dump(exclude_unset=True), pipe)
    check(
        core == {"geo": {"lx": 200.0}, "res": {"nx": 512, "ny": 48, "nz": 96}},
        "pipe alias internalize",
        core,
    )
    v = toml_model.model_validate(
        {"solver": {"tile_ktheta": 4, "tile_kz": 64}}
    )
    core = PS.internalize(v.model_dump(exclude_unset=True), pipe)
    check(
        core == {"solver": {"tile_kz": 4, "tile_kx": 64}},
        "pipe tile alias internalize",
        core,
    )
    for bad in (
        {"solver": {"tile_kx": 64}},  # internal name of an aliased field
        {"geo": {"eta": 0.5}},  # another flow's field
        {"geo": {"lx": 4.0}},  # internal name of an aliased field
        {"res": {"ny": 48}},  # internal name of an aliased field
        {"phys": {"block_mean_spanwise_velocity": True}},  # not pipe
        {"nonsense": {"x": 1}},  # unknown section
    ):
        try:
            toml_model.model_validate(bad)
            check(False, f"pipe rejects {bad}")
        except ValidationError:
            check(True, f"pipe rejects {bad}")

    # plane-couette: no driving on the surface (constant_bulk_velocity
    # is refused).
    couette = spec_for("plane-couette")
    couette_model = PS.build_surface_model(couette, settings=False)
    try:
        couette_model.model_validate({"phys": {"driving": "x"}})
        check(False, "couette rejects driving")
    except ValidationError:
        check(True, "couette rejects driving")

    # The wall-normal derivative knob is on every wall-bounded surface
    # (and, below, on no periodic one).
    for system in ("plane-couette", "pipe", "taylor-couette"):
        model = PS.build_surface_model(spec_for(system), settings=False)
        v = model.model_validate({"solver": {"wall_normal_matvec": "dense"}})
        check(
            v.model_dump(exclude_unset=True)
            == {"solver": {"wall_normal_matvec": "dense"}},
            f"{system} accepts solver.wall_normal_matvec",
        )

    # Periodic: wall-bounded fields are rejected outright.
    kol = spec_for("kolmogorov")
    kol_model = PS.build_surface_model(kol, settings=False)
    for bad in (
        {"geo": {"grid_type": "cgl"}},
        {"solver": {"backend": "dense"}},
        {"solver": {"wall_normal_matvec": "dense"}},
    ):
        try:
            kol_model.model_validate(bad)
            check(False, f"kolmogorov rejects {bad}")
        except ValidationError:
            check(True, f"kolmogorov rejects {bad}")
    # The mean-mode knob is *deferred* here, not absent: it parses
    # (deferred fields stay in the surface model) and ``internalize``
    # refuses it (``case_deferred``).  An explicit inert default is a
    # no-op and passes, which lets a snapshot predating the deferral
    # resume.
    v = kol_model.model_validate({"init": {"random_mean_flow": False}})
    PS.internalize(v.model_dump(exclude_unset=True), kol)
    check(True, "kolmogorov accepts an inert init.random_mean_flow")


def case_cli_parse() -> None:
    from pydantic_settings import CliApp

    import dnsjax.param_surface as PS
    from dnsjax.flows.registry import spec_for

    pipe = spec_for("pipe")
    cli_model = PS.build_surface_model(pipe, settings=True)

    args = [
        "--phys.re",
        "2300",
        "--res.nz",
        "512",
        "--res.nr",
        "48",
        "--res.ntheta",
        "96",
        "--geo.lz",
        "200.0",
    ]
    src = PS.make_cli_source(cli_model, system="pipe", cli_args=args)
    parsed = CliApp.run(cli_model, cli_args=args, cli_settings_source=src)
    dump = parsed.model_dump(exclude_unset=True)
    core = PS.internalize(dump, pipe)
    check(
        core.get("phys") == {"re": 2300.0}
        and core.get("res") == {"nx": 512, "ny": 48, "nz": 96}
        and core.get("geo") == {"lx": 200.0},
        "pipe CLI parse + internalize",
        core,
    )

    # An irrelevant flag exits with argparse code 2 and the flow-aware
    # message (the source parses eagerly at construction).
    bad = ["--geo.eta", "0.5"]
    try:
        src = PS.make_cli_source(cli_model, system="pipe", cli_args=bad)
        CliApp.run(cli_model, cli_args=bad, cli_settings_source=src)
        check(False, "pipe CLI rejects --geo.eta")
    except SystemExit as ex:
        check(ex.code == 2, "pipe CLI rejects --geo.eta", ex.code)


# ── Case C: deferred-feature messages ────────────────────────────────


def case_deferred() -> None:
    import dnsjax.param_surface as PS
    from dnsjax.flows.registry import spec_for

    pipe = spec_for("pipe")
    model = PS.build_surface_model(pipe, settings=False)
    v = model.model_validate({"geo": {"tilt_degree": 10.0}})
    try:
        PS.internalize(v.model_dump(exclude_unset=True), pipe)
        check(False, "pipe tilt deferred")
    except ValueError as ex:
        check("not implemented yet" in str(ex), "pipe tilt deferred", ex)

    kol = spec_for("kolmogorov")
    model = PS.build_surface_model(kol, settings=False)
    for section, field, value in (
        ("phys", "u_grid", 0.5),
        ("phys", "u_grid", 0.0),  # even zero: deferred wholesale
        ("init", "random_mean_flow", True),
    ):
        v = model.model_validate({section: {field: value}})
        try:
            PS.internalize(v.model_dump(exclude_unset=True), kol)
            check(False, f"kolmogorov {field}={value} deferred")
        except ValueError as ex:
            check(
                "not implemented yet" in str(ex),
                f"kolmogorov {field}={value} deferred",
                ex,
            )

    # The same knob on a non-Cartesian *wall-bounded* flow.
    pipe_model = PS.build_surface_model(pipe, settings=False)
    v = pipe_model.model_validate({"init": {"random_mean_flow": True}})
    try:
        PS.internalize(v.model_dump(exclude_unset=True), pipe)
        check(False, "pipe random_mean_flow deferred")
    except ValueError as ex:
        check(
            "not implemented yet" in str(ex),
            "pipe random_mean_flow deferred",
            ex,
        )


def case_lowres() -> None:
    """``[lowres]``: per-family names, the pressure knob, the refusals."""
    from pydantic import ValidationError

    import dnsjax.param_surface as PS
    import dnsjax.parameters as P
    from dnsjax.flows.registry import spec_for

    # The counts carry the flow's own res names; the pressure is on
    # the Cartesian surfaces only, deferred elsewhere.
    for system, names, pressure in (
        ("plane-poiseuille", ("nx", "ny", "nz"), True),
        ("pipe", ("nz", "nr", "ntheta"), False),
        ("taylor-couette", ("nz", "nr", "ntheta"), False),
        ("kolmogorov", ("nx", "ny", "nz"), False),
    ):
        spec = spec_for(system)
        model = PS.build_surface_model(spec, settings=False)
        section = {"it_lowres": 10, **dict.fromkeys(names, 4)}
        core = PS.internalize(
            model.model_validate({"lowres": section}).model_dump(
                exclude_unset=True
            ),
            spec,
        )
        check(
            core == {"lowres": {"it_lowres": 10, "nx": 4, "ny": 4, "nz": 4}},
            f"{system} [lowres] names follow res",
            core,
        )
        v = model.model_validate({"lowres": {"pressure": True}})
        try:
            PS.internalize(v.model_dump(exclude_unset=True), spec)
            check(pressure, f"{system} lowres.pressure on the surface")
        except ValueError as ex:
            check(
                not pressure and "not implemented yet" in str(ex),
                f"{system} lowres.pressure deferred",
                ex,
            )
        except ValidationError as ex:  # pragma: no cover - a surface slip
            check(False, f"{system} lowres.pressure parse", ex)

    # Off by default, on the flows that offer it as on the others.
    for system, want in (("plane-couette", False), ("pipe", False)):
        _reset()
        P.update_parameters(P.Parameters(phys={"system": system}))
        check(
            P.params.lowres.pressure is want,
            f"{system} lowres.pressure default {want}",
        )

    # A target above the run's, an odd Fourier target, and a custom
    # wall grid at another count are each refused.
    for lowres, geo, fragment in (
        ({"nx": 32}, {}, "exceeds"),
        ({"nz": 7}, {}, "must be even"),
        ({"ny": 9}, {"wall_grid": "grid.txt"}, "custom geo.wall_grid"),
    ):
        _reset()
        P.update_parameters(
            P.Parameters(
                phys={"system": "plane-couette"},
                res={"nx": 16, "ny": 17, "nz": 16},
                lowres=lowres,
            )
        )
        if geo:
            P.params.geo.wall_grid = geo["wall_grid"]
            P.params.geo.grid_type = None
        try:
            P.validate_parameters()
            check(False, f"lowres {lowres} refused")
        except ValueError as ex:
            check(fragment in str(ex), f"lowres {lowres} refused", ex)
    _reset()


# ── Case D: update_parameters spec dispatch ──────────────────────────


def case_derive_and_defaults() -> None:
    import dnsjax.parameters as P

    # pipe: u_grid materialized, scheme-dependent grid default.
    _reset()
    P.update_parameters(P.Parameters(phys={"system": "pipe"}))
    check(P.params.phys.u_grid == 0.5, "pipe u_grid materialized")
    check(P.derived_params.u_grid == 0.5, "pipe derived u_grid")
    check(
        P.params.geo.grid_type == "half-cgl",
        "pipe iterative-cn grid default",
        P.params.geo.grid_type,
    )
    P.update_parameters(P.Parameters(step={"scheme": "cnab2"}))
    check(
        P.params.geo.grid_type == "rigged-cgl",
        "pipe cnab2 grid default",
        P.params.geo.grid_type,
    )
    import math

    check(
        math.isclose(P.params.geo.lz, 2 * math.pi),
        "pipe lz = 2*pi (m0=1)",
    )
    P.validate_parameters()

    # A later system layer re-materializes stale per-flow defaults.
    _reset()
    P.update_parameters(P.Parameters(phys={"system": "pipe"}))
    P.update_parameters(P.Parameters(phys={"system": "plane-couette"}))
    check(
        P.params.phys.u_grid == 0.0,
        "couette u_grid re-materialized",
        P.params.phys.u_grid,
    )
    check(
        P.params.geo.grid_type == "cgl",
        "couette grid default",
        P.params.geo.grid_type,
    )
    # So does a value the previous flow derived.
    check(
        P.params.geo.lz == P.Geometry().lz,
        "the pipe's derived lz does not reach couette",
        P.params.geo.lz,
    )
    P.validate_parameters()

    # taylor-couette: re derived from re1; a direct assignment is
    # silently overwritten.
    _reset()
    P.params.phys.re = 123.0
    P.update_parameters(
        P.Parameters(
            phys={"system": "taylor-couette", "re1": 500.0, "re2": -200.0},
            geo={"eta": 0.71},
        )
    )
    check(P.params.phys.re == 500.0, "taylor-couette re = re1")
    P.validate_parameters()

    # A wedge sets the azimuthal length.
    _reset()
    P.update_parameters(P.Parameters(phys={"system": "pipe"}, geo={"m0": 2}))
    check(
        math.isclose(P.params.geo.lz, math.pi),
        "pipe wedge lz = 2*pi/m0",
        P.params.geo.lz,
    )
    P.validate_parameters()

    # Its required parameters may be split between parameters.toml and
    # the command line, which also overrides an unusable pair.
    from dnsjax.bootstrap import resolve_parameters

    for toml, re2, expected in (
        ("re1 = 500.0", "-200", 500.0),
        ("re1 = 0.0\nre2 = 0.0", "300", 300.0),
    ):
        _reset()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "parameters.toml"
            path.write_text(f'[phys]\nsystem = "taylor-couette"\n{toml}\n')
            resolve_parameters(
                ["--phys.re2", re2, "--geo.eta", "0.71"], toml_path=path
            )
        check(
            P.params.phys.re == expected,
            "taylor-couette parameters split between the file and the CLI",
            P.params.phys.re,
        )

    # taylor-couette still validates its control parameters.
    _reset()
    try:
        P.update_parameters(P.Parameters(phys={"system": "taylor-couette"}))
        check(False, "taylor-couette requires eta")
    except ValueError as ex:
        check("geo.eta" in str(ex), "taylor-couette requires eta", ex)


def case_validate_guards() -> None:
    import dnsjax.parameters as P

    # m0 on a Cartesian flow: rejected (direct assignment path).
    _reset()
    P.update_parameters(P.Parameters(phys={"system": "plane-couette"}))
    P.params.geo.m0 = 3
    try:
        P.validate_parameters()
        check(False, "m0 rejected for cartesian")
    except ValueError as ex:
        check("wedge" in str(ex), "m0 rejected for cartesian", ex)

    # constant_bulk_velocity is banned for plane-couette.
    _reset()
    P.update_parameters(P.Parameters(phys={"system": "plane-couette"}))
    P.params.phys.driving = "constant_bulk_velocity"
    try:
        P.validate_parameters()
        check(False, "couette cbv rejected")
    except ValueError as ex:
        check("plane-couette" in str(ex), "couette cbv rejected", ex)

    # Cross-family grid names are rejected at validation.
    _reset()
    P.update_parameters(
        P.Parameters(phys={"system": "pipe"}, geo={"grid_type": "half-cgl"})
    )
    P.params.geo.grid_type = "cgl"  # direct assignment of a wrong name
    try:
        P.validate_parameters()
        check(False, "pipe rejects plain cgl")
    except ValueError as ex:
        check("grid_type" in str(ex), "pipe rejects plain cgl", ex)

    # half-cgl requires iterative-cn.
    _reset()
    try:
        P.update_parameters(
            P.Parameters(
                phys={"system": "pipe"},
                geo={"grid_type": "half-cgl"},
                step={"scheme": "cnab2"},
            )
        )
        P.validate_parameters()
        check(False, "half-cgl needs iterative-cn")
    except ValueError as ex:
        check("half-cgl" in str(ex), "half-cgl needs iterative-cn", ex)

    # Fourier axes must be even, reported under the flow's *public*
    # field name (a pipe's axial axis is res.nz, not the internal
    # res.nx) -- and the wall-normal grid, which is not a Fourier
    # axis, must stay free to be odd.
    _reset()
    try:
        P.update_parameters(
            P.Parameters(phys={"system": "pipe"}, res={"nx": 9})
        )
        P.validate_parameters()
        check(False, "odd axial Fourier count rejected (pipe)")
    except ValueError as ex:
        check(
            "res.nz = 9 must be even" in str(ex),
            "odd axial Fourier count rejected (pipe)",
            ex,
        )

    _reset()
    try:
        P.update_parameters(
            P.Parameters(phys={"system": "pipe"}, res={"nz": 15})
        )
        P.validate_parameters()
        check(False, "odd azimuthal Fourier count rejected (pipe)")
    except ValueError as ex:
        check(
            "res.ntheta = 15 must be even" in str(ex),
            "odd azimuthal Fourier count rejected (pipe)",
            ex,
        )

    # ny is a Fourier axis for the triply-periodic family only.
    _reset()
    try:
        P.update_parameters(
            P.Parameters(phys={"system": "kolmogorov"}, res={"ny": 15})
        )
        P.validate_parameters()
        check(False, "odd ny rejected for kolmogorov")
    except ValueError as ex:
        check(
            "res.ny = 15 must be even" in str(ex),
            "odd ny rejected for kolmogorov",
            ex,
        )

    _reset()
    P.update_parameters(
        P.Parameters(phys={"system": "plane-couette"}, res={"ny": 15})
    )
    P.validate_parameters()
    check(True, "odd wall-normal ny still allowed (plane-couette)")

    # u_grid on a periodic system: deferred error (direct assignment).
    _reset()
    P.update_parameters(P.Parameters(phys={"system": "kolmogorov"}))
    P.params.phys.u_grid = 0.5
    try:
        P.validate_parameters()
        check(False, "periodic u_grid deferred")
    except ValueError as ex:
        check(
            "not implemented yet" in str(ex),
            "periodic u_grid deferred",
            ex,
        )

    # The GPU kernels: a platform that one does not compile for, and a
    # tile that Mosaic cannot distribute, by the flow's names of the axes.
    for system, platform, solver, message in (
        ("plane-couette", "cpu", {"gpu_kernel": "triton"}, "'cuda' or 'rocm'"),
        ("plane-couette", "rocm", {"gpu_kernel": "mosaic"}, "not 'rocm'"),
        (
            "pipe",
            "cuda",
            {"gpu_kernel": "mosaic", "tile_kz": 2},
            "solver.tile_ktheta * solver.tile_kz is 64",
        ),
    ):
        _reset()
        P.update_parameters(
            P.Parameters(
                phys={"system": system},
                dist={"platform": platform},
                solver=solver,
            )
        )
        label = f"{solver} refused on {platform}"
        try:
            P.validate_parameters()
            check(False, label)
        except ValueError as ex:
            check(message in str(ex), label, ex)


# ── Case E: externalize / internalize_stored ─────────────────────────


def case_externalize() -> None:
    import math

    import dnsjax.param_surface as PS
    import dnsjax.parameters as P
    from dnsjax.flows.registry import internalize_stored, spec_for

    _reset()
    P.update_parameters(
        P.Parameters(
            phys={"system": "pipe", "re": 2300.0},
            res={"nx": 64, "ny": 24, "nz": 32},
        )
    )
    P.validate_parameters()
    pipe = spec_for("pipe")
    out = PS.externalize(P.params, pipe)
    check(
        set(out["res"])
        == {
            "nz",
            "nr",
            "ntheta",
            "fd_order",
            "consistent_imm",
            "double_precision",
        },
        "externalize res keys public",
        sorted(out["res"]),
    )
    check(
        out["res"]["nz"] == 64
        and out["res"]["nr"] == 24
        and out["res"]["ntheta"] == 32,
        "externalize alias values",
        out["res"],
    )
    check("re1" not in out["phys"], "externalize filters re1")
    check(
        "lz" in out["geo"] and "lx" not in out["geo"], "externalize geo public"
    )
    check(out["phys"]["u_grid"] == 0.5, "externalize materialized u_grid")
    check("tilt_degree" not in out["geo"], "externalize skips deferred")

    back = internalize_stored(out, "pipe", rehydrate=True)
    check(
        back["res"]
        == {
            "nx": 64,
            "ny": 24,
            "nz": 32,
            "fd_order": P.params.res.fd_order,
            "consistent_imm": P.params.res.consistent_imm,
            "double_precision": True,
        },
        "internalize_stored res",
        back["res"],
    )
    check(
        math.isclose(back["geo"]["lz"], 2 * math.pi),
        "rehydrate fills internal lz",
        back["geo"].get("lz"),
    )

    # Rehydrate matches derive for the hidden-derived Taylor-Couette re.
    _reset()
    P.update_parameters(
        P.Parameters(
            phys={"system": "taylor-couette", "re1": 500.0, "re2": -200.0},
            geo={"eta": 0.71},
        )
    )
    P.validate_parameters()
    tc = spec_for("taylor-couette")
    stored = PS.externalize(P.params, tc)
    check(
        "re" not in stored["phys"],
        "Taylor-Couette hides derived re",
        sorted(stored["phys"]),
    )
    back = internalize_stored(stored, "taylor-couette", rehydrate=True)
    check(
        math.isclose(back["phys"]["re"], P.params.phys.re),
        "Taylor-Couette rehydrate matches derive (re)",
        (back["phys"].get("re"), P.params.phys.re),
    )


# ── Case E2: extension sections ──────────────────────────────────────


class _Example:
    """The model of a test extension section, made on first use."""

    model = None


def _example_extension():
    """Register (once) and return ``[example]``, a wall-bounded section.

    ``modes`` switches it on and ``it_example`` is its off cadence; its
    validate refuses a configured section on a flow without walls, as a
    section that only makes sense there must (validate hooks dispatch
    unconditionally).
    """
    from pydantic import BaseModel

    from dnsjax.extensions import ParamExtension, register_extension
    from dnsjax.flows.registry import walled_systems

    if _Example.model is None:

        class ExampleSection(BaseModel):
            modes: str | None = None
            it_example: int | None = None

        _Example.model = ExampleSection

    def validate(values, params) -> None:
        if values.modes is not None and (
            params.phys.system not in walled_systems
        ):
            raise ValueError("example.modes: wall-bounded systems only")

    return register_extension(
        ParamExtension(
            name="example",
            model=_Example.model,
            relevant=lambda system: system in walled_systems,
            summary="A test section.",
            validate=validate,
            off_cadences=("it_example",),
            configured=lambda values: values.modes is not None,
        )
    )


def case_extensions() -> None:
    from pydantic_settings import CliApp

    import dnsjax.param_surface as PS
    import dnsjax.parameters as P
    from dnsjax.extensions import (
        apply_extension_layer,
        relevant_extensions,
        reset_extensions,
    )
    from dnsjax.flows.registry import spec_for
    from dnsjax.param_surface import recorded_params_dump

    check("jax" not in sys.modules, "extensions stay JAX-free")
    example = _example_extension()

    # CLI parse: extension flags land in the overlays, not the core.
    pp = spec_for("plane-poiseuille")
    exts = tuple(relevant_extensions("plane-poiseuille").values())
    check(
        "example" in [e.name for e in exts],
        "plane-poiseuille relevant extensions",
        [e.name for e in exts],
    )
    cli_model = PS.build_surface_model(pp, settings=True, extensions=exts)
    args = [
        "--phys.re",
        "500",
        "--example.modes",
        "3,0",
        "--example.it_example",
        "10",
    ]
    src = PS.make_cli_source(
        cli_model, system="plane-poiseuille", cli_args=args
    )
    parsed = CliApp.run(cli_model, cli_args=args, cli_settings_source=src)
    core, overlays = PS.split_extensions(
        parsed.model_dump(exclude_unset=True), exts
    )
    check(
        core.get("phys") == {"re": 500.0} and "example" not in core,
        "extension flags split from core",
        core,
    )
    check(
        overlays == {"example": {"modes": "3,0", "it_example": 10}},
        "extension overlay contents",
        overlays,
    )

    # apply_extension_layer mutates the live singleton in place.
    try:
        apply_extension_layer(overlays)
        check(
            example.values.modes == "3,0" and example.values.it_example == 10,
            "apply_extension_layer mutates singleton",
        )

        # The recorded params dump carries the extension sections and
        # the flow-relevant public-named core surface.
        _reset()  # also resets the extension singletons
        apply_extension_layer(overlays)
        P.update_parameters(P.Parameters(phys={"system": "plane-poiseuille"}))
        dump = recorded_params_dump(P.params)
        check(
            dump.get("example") == {"modes": "3,0", "it_example": 10},
            "recorded_params_dump embeds extensions",
            dump.get("example"),
        )
        check(
            "re1" not in dump["phys"]
            and dump["phys"]["system"] == "plane-poiseuille",
            "recorded_params_dump is the filtered public surface",
            sorted(dump["phys"]),
        )

        # Irrelevant system: the section leaves the metadata dump...
        _reset()
        P.update_parameters(P.Parameters(phys={"system": "kolmogorov"}))
        dump = recorded_params_dump(P.params)
        check(
            "example" not in dump,
            "recorded_params_dump filters irrelevant extensions",
        )
        # ... but a *configured* section on an unsupported system is
        # still rejected (direct assignment bypasses the strict
        # surface; the validate hooks dispatch unconditionally).
        example.values.modes = "3,0"
        example.values.it_example = 2
        try:
            P.validate_parameters()
            check(False, "a walled-only section on periodic rejected")
        except ValueError as ex:
            check(
                "wall-bounded" in str(ex),
                "a walled-only section on periodic rejected",
                ex,
            )
    finally:
        reset_extensions()
    check(
        example.values.modes is None and example.values.it_example is None,
        "reset_extensions restores defaults",
    )


# ── Case F: sample-TOML round trip ───────────────────────────────────


def case_sample_toml() -> None:
    import dnsjax.param_surface as PS
    from dnsjax.extensions import relevant_extensions
    from dnsjax.flows.registry import SPECS

    for system, spec in SPECS.items():
        exts = tuple(relevant_extensions(system).values())
        text = PS.render_sample_toml(spec, exts)
        data = tomllib.loads(text)
        # Section headers parse as empty tables; the only active value
        # must be phys.system (every default is commented out --
        # extension sections included).
        active = {s: v for s, v in data.items() if v}
        check(
            active == {"phys": {"system": system}},
            f"sample toml {system}: only system active",
            active,
        )
        check(
            all(f"[{e.name}]" in text for e in exts),
            f"sample toml {system}: extension sections rendered",
        )
        model = PS.build_surface_model(spec, settings=False, extensions=exts)
        model.model_validate(data)
        check(True, f"sample toml {system} validates")


# ── Case F2: --help shows the whole surface ─────────────────────────


def case_help_completeness() -> None:
    """Every parameter a surface accepts is listed by its ``--help``.

    In-process (the help path is JAX-free and exits at the parser):
    the bare help lists the global fields, and ``--help <system>``
    every non-deferred field of that flow's surface plus the fields of
    its relevant extension sections.
    """
    import contextlib
    import io
    import re
    from unittest import mock

    from dnsjax.bootstrap import resolve_parameters
    from dnsjax.extensions import relevant_extensions
    from dnsjax.flows import registry as R
    from dnsjax.param_surface import surface_entries

    def help_flags(*args: str) -> set[str]:
        out = io.StringIO()
        # Python's argparse colours its help unless told otherwise,
        # and a FORCE_COLOR in the host env would split the flags.
        with (
            mock.patch.dict(os.environ, {"NO_COLOR": "1"}),
            contextlib.redirect_stdout(out),
            contextlib.suppress(SystemExit),
        ):
            resolve_parameters(["--help", *args], toml_path=False)
        return set(re.findall(r"--(\w+\.\w+)", out.getvalue()))

    want = {f"{section}.{name}" for section, name in R.GLOBAL_FIELDS}
    got = help_flags()
    check(
        got == want,
        "bare --help lists exactly the global fields",
        sorted(got ^ want),
    )
    for system, spec in R.SPECS.items():
        want = {
            f"{e.section}.{e.public}"
            for e in surface_entries(spec)
            if e.deferred_message is None
        }
        for name, ext in relevant_extensions(system).items():
            want |= {f"{name}.{field}" for field in ext.model.model_fields}
        got = help_flags(system)
        check(
            got == want,
            f"--help {system} lists its whole surface",
            sorted(got ^ want),
        )


# ── Case G: entry-point smoke (help / sample-toml / strict errors) ───


def case_refusals() -> None:
    """A refused parameter set ends in one ``error:`` line.

    From every layer that can carry it, under the entry point's own
    name, with no traceback (the exit is a ``SystemExit`` whose code is
    the line).
    """
    from dnsjax.bootstrap import resolve_parameters

    couette = ("--phys.system", "plane-couette")
    tc = ("--phys.system", "taylor-couette")
    rows = (
        ("a missing parameter", (*tc, "--geo.eta", "0.7"), "", "phys.re1"),
        ("an odd Fourier count", (*couette, "--res.nx", "7"), "", "even"),
        (
            "a value out of range",
            (*couette, "--geo.grid_stretch", "-1"),
            "",
            "--geo.grid_stretch: ",
        ),
        (
            "a shrink ratio above 1",
            (*couette, "--step.dt_min_change", "1.5"),
            "",
            "--step.dt_min_change: ",
        ),
        (
            "a growth ratio below 1",
            couette,
            "[step]\ndt_max_change = 0.9\n",
            "parameters.toml: step.dt_max_change: ",
        ),
        (
            "a field of another flow",
            couette,
            "[geo]\neta = 0.5\n",
            "parameters.toml: geo.eta is not a parameter of flow",
        ),
        (
            "a former name",
            couette,
            "[solver]\npallas_block_m1 = 64\n",
            "it is solver.tile_kx now",
        ),
        (
            "a former name, in the geometry's own",
            ("--phys.system", "pipe"),
            "[solver]\npallas_block_m1 = 64\n",
            "it is solver.tile_kz now",
        ),
        (
            "a former name of a field this flow lacks",
            ("--phys.system", "kolmogorov"),
            "[solver]\npallas_block_m1 = 64\n",
            "see `entry --help kolmogorov`",
        ),
    )
    for label, argv, toml, needle in rows:
        _reset()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "parameters.toml"
            path.write_text(toml)
            try:
                resolve_parameters(list(argv), toml_path=path, prog="entry")
                message = None
            except SystemExit as ex:
                message = str(ex.code)
        check(
            message is not None
            and message.startswith("entry: error: ")
            and "\n" not in message
            and needle in message,
            f"{label}: one error line",
            message,
        )
    _reset()


def case_entry_smoke() -> None:
    # Hermetic cwd: the entry point reads ./parameters.toml, so a repo
    # root config must not shape these checks.
    tmp = tempfile.mkdtemp(prefix="param_surface_smoke_")

    def run(*args: str, module: str = "dnsjax") -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", module, *args],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=tmp,
            # Deterministic plain help: a FORCE_COLOR in the host env
            # (agent harnesses set one) breaks the substring checks.
            env={**os.environ, "NO_COLOR": "1"},
        )

    r = run("--help")
    check(r.returncode == 0, "--help exits 0", r.stderr[-300:])
    check(
        "flows (geometry: systems):" in r.stdout
        and "plane-couette" in r.stdout,
        "--help lists flows",
    )
    check(
        "--phys.re1" not in r.stdout and "--geo.eta" not in r.stdout,
        "--help hides flow-specific fields",
    )
    check(
        "Flow system to integrate" in r.stdout,
        "--help shows descriptions",
    )

    r = run("--help", "pipe")
    check(r.returncode == 0, "--help pipe exits 0", r.stderr[-300:])
    check(
        "--res.nr" in r.stdout and "--res.ntheta" in r.stdout,
        "--help pipe shows aliases",
    )
    check("--geo.eta" not in r.stdout, "--help pipe hides eta")
    check("rigged-cgl" in r.stdout, "--help pipe shows grid choices")

    r = run("--phys.system", "taylor-couette", "--help")
    check(
        r.returncode == 0 and "--phys.re1" in r.stdout,
        "--phys.system X --help works",
    )

    for flag in ("--sample-toml", "--help"):
        r = run(flag, "pipee")
        check(
            r.returncode != 0 and "unknown flow system 'pipee'" in r.stderr,
            f"{flag} refuses an unknown flow",
            (r.returncode, r.stderr[-200:]),
        )

    r = run("--sample-toml", "pipe")
    check(r.returncode == 0, "--sample-toml exits 0", r.stderr[-300:])
    try:
        data = tomllib.loads(r.stdout)
        check(
            data.get("phys") == {"system": "pipe"},
            "--sample-toml output parses clean",
            data,
        )
    except tomllib.TOMLDecodeError as ex:
        check(False, "--sample-toml output parses clean", ex)

    r = run("--phys.system", "pipe", "--geo.eta", "0.5")
    check(r.returncode == 2, "irrelevant CLI flag exits 2", r.returncode)
    check(
        "pipe" in r.stderr and "--geo.eta" in r.stderr,
        "irrelevant CLI flag names flow",
        r.stderr[-300:],
    )
    r = run("--phys.system", "pipe", "--solver.pallas_block_m1", "64")
    check(
        r.returncode == 2 and "is --solver.tile_kz now" in r.stderr,
        "a former CLI flag names the present one",
        r.stderr[-300:],
    )

    # An entry point's own section is on its bare --help and on each
    # flow's.  In subprocesses: importing the driver registers its
    # section.
    tg = "dnsjax.analysis.transient_growth"
    for args in ((), ("kolmogorov",), ("pipe",)):
        r = run("--help", *args, module=tg)
        check(
            r.returncode == 0 and "--tg." in r.stdout,
            f"transient-growth --help {' '.join(args)}: shows --tg.",
            r.stderr[-300:],
        )


# ── runner ───────────────────────────────────────────────────────────


def main() -> int:
    case_coherence()
    case_total_field()
    case_surface_strictness()
    case_cli_parse()
    case_deferred()
    case_lowres()
    case_derive_and_defaults()
    case_validate_guards()
    case_externalize()
    case_extensions()
    case_sample_toml()
    case_help_completeness()
    case_refusals()
    case_entry_smoke()

    return finish("parameter-surface")


if __name__ == "__main__":
    sys.exit(main())
