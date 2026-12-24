r"""The sPTT flows' own machinery, on both geometries.

Their equations, step and statistics are compared with dense solves and
direct sums in ``lab/tests/test_dense_step.py``.  What that comparison
cannot see is checked here, for ``viscoelastic-dean`` and
``viscoelastic-pipe`` alike:

1. importing the flow builds its own geometry alone: each geometry's
   grid is constructed at import, so a stray import would build a second
   one in every run;
2. the laminar conformation is the equilibrium of the laminar shear at
   `$\epsilon > 0$` too: at `$\kappa = 0$` its slice of the right-hand
   side vanishes (the velocity balances at `$\epsilon = 0$` alone, where
   ``lab/tests/test_laminar_smoke.py`` steps the pair);
3. the corrector's norm of the conformation is the Frobenius norm of the
   tensor, on physical and on spin components;
4. the closed form of a tensor's smallest eigenvalue returns that of
   tensors built from known ones, in both precisions;
5. the right-hand side transforms its fields in one batch each way (36
   and 9), and ``solver.rhs_transform_chunks`` splits the first without
   changing the result;
6. the random start stretches the laminar conformation without costing
   it its positive definiteness, between the grid points too;
7. the probe stream, which converts columns rather than whole states,
   crosses the component-basis boundary and labels its components as the
   snapshot does;
8. the pipe refuses the half-CGL grid under ``cnab2``, as ``pipe`` does.

Usage::

    uv run python lab/tests/test_viscoelastic.py
    uv run python lab/tests/test_viscoelastic.py --system viscoelastic-pipe
"""

from __future__ import annotations

import argparse
import importlib
import sys
from types import SimpleNamespace

import _repo  # noqa: F401 -- the core suite's helpers
from _cnab2 import count_ffts
from _live import report, run_live
from _one_device import configure

#: ``flow -> (its geometry module, a word that only the modules of the
#: other geometry hold in their names)``.
CASES = {
    "viscoelastic-dean": ("annular_viscoelastic", "cylindrical"),
    "viscoelastic-pipe": ("cylindrical_viscoelastic", "annular"),
}


def _check_import(other: str) -> None:
    bad = sorted(m for m in sys.modules if other in m)
    assert not bad, f"modules of the other geometry: {bad}"


def _check_laminar(mod, geometry) -> None:
    import numpy as np

    state = mod.to_solver_basis(mod.init_state())
    rhs = np.asarray(geometry._get_rhs(state, geometry.fourier, mod.flow))
    error = np.abs(rhs[3:]).max() / np.abs(np.asarray(state[3:9])).max()
    assert error < 1e-12, f"conformation right-hand side {error:.1e}"


def _check_norm(mod, geometry, noise) -> None:
    import numpy as np
    from dnsjax_lab.geometries.wall_bounded import _viscoelastic_common as vc

    from dnsjax.geometries.wall_bounded import get_norm2

    metric = geometry.fourier.k_metric, mod.flow.y_weights
    # Stored order: c_zz, c_rz, c_theta_z, c_rr, c_theta_theta, c_r_theta;
    # an off-diagonal component enters the tensor twice.
    twice = np.sqrt([1, 2, 2, 1, 1, 2])[:, None, None, None]
    expected = float(get_norm2(twice * noise[3:], *metric))
    norm = float(vc.get_norm2_conformation(noise[3:], *metric))
    assert abs(norm / expected - 1) < 1e-12, f"{norm} against {expected}"
    # Solver order: c_zz, c_z+, c_z-, c_+-, c_++, c_--.
    weight = np.sqrt([1, 1, 1, 1 / 2, 1 / 4, 1 / 4])
    spin = weight[:, None, None, None] * vc.to_spin_basis(noise)[3:]
    norm = float(get_norm2(spin, *metric))
    assert abs(norm / expected - 1) < 1e-12, f"{norm} against {expected}"


def _check_eigenvalue() -> None:
    import numpy as np
    from dnsjax_lab.geometries.wall_bounded import _viscoelastic_common as vc

    rng = np.random.default_rng(3)
    turn = np.linalg.qr(rng.standard_normal((400, 3, 3)))[0]
    spectra = {
        "spread": (0.3, 2.0, 5e3),
        "negative": (-40.0, 0.2, 5e3),
        "two small equal": (0.5, 0.5, 5e3),
        "two large equal": (0.5, 5e3, 5e3),
        "isotropic": (1.0, 1.0, 1.0),
        "all negative": (-3.0, -2.0, -1.0),
        "singular": (0.0, 1.0, 1e3),
    }
    for name, values in spectra.items():
        tensor = np.einsum("nij,j,nkj->nik", turn, np.array(values), turn)
        # The tensors as they are and diagonal, where the rows vanish.
        diagonal = np.array([np.diag(np.roll(values, k)) for k in range(3)])
        tensor = np.concatenate([tensor, diagonal])
        stored = np.array([tensor[:, i, j] for i, j in vc._STORED])
        for dtype, tol in ((np.float64, 1e-14), (np.float32, 1e-5)):
            got = np.asarray(vc.smallest_eigenvalue(stored.astype(dtype)))
            error = np.abs(got - values[0]).max() / np.abs(values).max()
            assert error < tol, f"{name}, {dtype.__name__}: off by {error:.1e}"


def _check_random_start(mod, geometry) -> None:
    import numpy as np
    from dnsjax_lab.geometries.wall_bounded import _viscoelastic_common as vc

    from dnsjax.harmonics import complex_harmonics
    from dnsjax.parameters import params

    laminar = np.asarray(mod.init_state())
    draw = (0.1, 0.4, 0.4, 0.14, 7)
    params.init.random_conformation_amplitude = 0.0
    start = np.asarray(mod.init_random_state(*draw))
    assert np.array_equal(start[3:], laminar[3:]), "amplitude 0 is laminar"
    # A stretch far past where I + n turns singular, seen between the
    # grid points too.
    params.init.random_conformation_amplitude = 10.0
    c = np.asarray(mod.init_random_state(*draw))[3:]
    params.init.random_conformation_amplitude = 0.0
    wall = np.abs(c - laminar[3:])[:, -1].max() / np.abs(laminar[3:]).max()
    assert wall < 1e-14, f"the wall value moved by {wall:.1e}"
    angle = 2 * np.pi * np.arange(37) / 37
    m = complex_harmonics(params.res.nz)
    kz = np.arange(params.res.nx // 2)
    in_theta = np.exp(1j * np.outer(angle, m))
    in_z = np.exp(1j * np.outer(angle, kz)) * np.where(kz > 0, 2, 1)
    # The plane kz = 0 holds conjugate pairs: its sum over m is real.
    plane = np.einsum("tm,crm->crt", in_theta, c[..., 0])
    assert np.abs(plane.imag).max() <= 1e-12 * np.abs(plane).max()
    c = np.einsum("tm,zk,crmk->rtzc", in_theta, in_z, c, optimize=True)
    tensor = c.real[..., np.array(vc._ENTRY)]
    lowest = np.linalg.eigvalsh(tensor)[..., 0]
    before = np.linalg.eigvalsh(
        laminar[3:, :, 0, 0].real.T[:, np.array(vc._ENTRY)]
    )[:, 0]
    ratio = (lowest.min(axis=(1, 2)) / before).min()
    assert ratio > 0.5 - 1e-9, f"an eigenvalue fell to {ratio:.3f} of laminar"
    change = np.abs(lowest - before[:, None, None]).max()
    assert change > 0.1, f"the stretch moved it by {change:.1e} only"


def _check_transforms(mod, geometry, noise) -> None:
    import jax
    import numpy as np

    from dnsjax.parameters import params

    def rhs(state):
        return geometry._get_rhs(state, geometry.fourier, mod.flow)

    count, *_ = count_ffts(jax.make_jaxpr(rhs)(noise).jaxpr)
    # Two per batch and direction; one per field would be ~90.
    assert 0 < count <= 8, f"{count} transforms in one right-hand side"
    whole = np.asarray(rhs(noise))
    for chunks in (3, 5):
        params.solver.rhs_transform_chunks = chunks
        jax.clear_caches()  # the count is read when the program is traced
        split, *_ = count_ffts(jax.make_jaxpr(rhs)(noise).jaxpr)
        # The knob splits the inverse batch, not the forward one.
        want = (chunks + 1) * count // 2
        assert split == want, f"{split} transforms in {chunks} chunks"
        error = np.abs(np.asarray(rhs(noise)) - whole).max()
        assert error <= 1e-14 * np.abs(whole).max(), (
            f"{chunks} chunks change the right-hand side by {error:.1e}"
        )
    params.solver.rhs_transform_chunks = 1


def _check_probes(noise) -> None:
    import numpy as np
    from dnsjax_lab.extensions.probes import (
        _component_labels,
        build_mode_extractor,
    )
    from dnsjax_lab.geometries.wall_bounded._viscoelastic_common import (
        from_spin_basis,
    )

    from dnsjax.analysis._core import geometry_info
    from dnsjax.parameters import params

    assert _component_labels(9) == list(geometry_info(params).components)
    modes = [(0, 0), (2, 1)]
    columns = np.asarray(build_mode_extractor(modes)(noise))
    physical = np.asarray(from_spin_basis(noise))
    assert not np.allclose(physical, noise)
    for column, (i2, i3) in zip(columns, modes, strict=True):
        error = np.abs(column - physical[:, :, i2, i3]).max()
        assert error < 1e-13, f"mode ({i2}, {i3}) off by {error:.1e}"


def _check_grid(system: str) -> None:
    from dnsjax.flows.registry import spec_for

    chosen = SimpleNamespace(
        res=SimpleNamespace(consistent_imm=True),
        geo=SimpleNamespace(grid_type="half-cgl"),
        step=SimpleNamespace(scheme="iterative-cn"),
    )
    validate = spec_for(system).validate
    validate(chosen, None)
    chosen.step.scheme = "cnab2"
    try:
        validate(chosen, None)
    except ValueError as exc:
        assert "half-cgl" in str(exc), str(exc)
    else:
        raise AssertionError("half-cgl accepted under cnab2")


def worker(system: str) -> None:
    """Every check on one flow, in a process of its own."""
    geometry_name, other = CASES[system]
    configure(
        phys={
            "system": system,
            "el": 5.0,
            "wi": 5.0,
            "epsilon": 0.01,
            "kappa": 0.0,
        },
        res={"nx": 8, "ny": 25, "nz": 8, "fd_order": 4},
    )
    import jax
    import numpy as np

    from dnsjax.flows.registry import spec_for
    from dnsjax.sharding import sharding

    mod = importlib.import_module(spec_for(system).flow_module)
    geometry = importlib.import_module(
        f"dnsjax_lab.geometries.wall_bounded.{geometry_name}"
    )
    rng = np.random.default_rng(1)
    parts = rng.standard_normal((2, *mod.init_state().shape))
    noise = jax.device_put(
        parts[0] + 1j * parts[1], sharding.spec_vector_shard
    )

    checks = {
        "the other geometry is not imported": lambda: _check_import(other),
        "the laminar conformation": lambda: _check_laminar(mod, geometry),
        "the conformation norm": lambda: _check_norm(mod, geometry, noise),
        "the smallest eigenvalue": _check_eigenvalue,
        "the random start": lambda: _check_random_start(mod, geometry),
        "the transforms": lambda: _check_transforms(mod, geometry, noise),
        "the probe columns": lambda: _check_probes(noise),
    }
    if system == "viscoelastic-pipe":
        checks["the half-CGL grid"] = lambda: _check_grid(system)
    failed = 0
    for name, check in checks.items():
        try:
            check()
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}", flush=True)
        else:
            print(f"  PASS  {name}", flush=True)
    if failed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--system", choices=list(CASES), default=None)
    parser.add_argument("--worker", choices=list(CASES), default=None)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    failures = []
    systems = [args.system] if args.system else list(CASES)
    for system in systems:
        result = run_live([sys.executable, __file__, "--worker", system])
        if result.returncode:
            lines = (result.stdout + result.stderr).strip().splitlines()
            failures.append(
                (system, next((x for x in lines if "FAIL" in x), lines[-1]))
            )
    raise SystemExit(report(len(systems) - len(failures), failures))


if __name__ == "__main__":
    main()
