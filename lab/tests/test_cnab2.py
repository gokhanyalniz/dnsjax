r"""CN/AB2 scheme guards for the lab's flows.

The lab's cases of ``tests/test_cnab2.py`` (the worker:
``tests/_cnab2.py``):

- **Dean** (total field, ``base_flow = 0``): without the mean
  coupling ``l_bf`` is identically 0, and with it ``l_bf == L_mf`` --
  the mean-flow coupling is the whole coupling; the regime where the
  split and unsplit correctors differ most.
- **The viscoelastic split** (9-component total field, both
  geometries; ``_check_viscoelastic_split``): (a) ``_l_bf`` is
  FFT-free (jaxpr); (b) with the mean coupling off it is exactly the
  polymer-stress divergence (velocity) + linear relaxation
  (conformation) + the moving-frame term, to machine precision
  (``SPLIT_RTOL``).

Run::

    uv run python lab/tests/test_cnab2.py
    uv run python lab/tests/test_cnab2.py --system dean
"""

from __future__ import annotations

import argparse

import _repo  # noqa: F401 -- the core suite's helpers
from _cnab2 import LX, SPLIT_RTOL, count_ffts, run_cases, worker


def _check_viscoelastic_split(gmod, fmod, state, fourier_, flow_) -> None:
    r"""Viscoelastic CN/AB2 ``_l_bf`` split guards (both geometries).

    Checks (a) and (b) of the module docstring.  The 9-component split
    differs from the perturbation flows: the velocity slice adds the
    polymer-stress divergence, the conformation slice is mean advection
    / stretching (gated by ``implicit_mean_coupling``) plus the
    always-implicit linear relaxation.  With the gate open the whole
    split is compared with sums in ``lab/tests/test_dense_step.py``.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from dnsjax.parameters import derived_params, params

    coef = (1.0 - params.phys.beta) / (params.phys.re * params.phys.wi)
    faclin = (1.0 - 3.0 * params.phys.epsilon) / params.phys.wi

    rhs = np.asarray(gmod._get_rhs(state, fourier_, flow_))
    scale = float(np.max(np.abs(rhs)))
    assert np.isfinite(scale) and scale > 0

    # (a) _l_bf is FFT-free (the premise of the 1-FFT/step scheme).
    lbf_jaxpr = jax.make_jaxpr(lambda s: gmod._l_bf(s, fourier_, flow_))(
        state
    ).jaxpr
    lbf_ffts, _, _ = count_ffts(lbf_jaxpr)
    assert lbf_ffts == 0, f"viscoelastic _l_bf not FFT-free ({lbf_ffts})"
    print(f"{params.phys.system}: _l_bf is FFT-free")

    # l_bf with the instantaneous mean-flow coupling off.
    assert params.step.implicit_mean_coupling
    params.step.implicit_mean_coupling = False
    try:
        l_off = np.asarray(gmod._l_bf(state, fourier_, flow_))
    finally:
        params.step.implicit_mean_coupling = True

    # (b) The frame term is *always* implicit (both slices,
    # mode-diagonal) and nonzero whenever the flow's ``phys.u_grid`` is:
    # the axially driven viscoelastic pipe's (default 1/2), not the
    # azimuthally driven Dean's (default 0).
    frame = np.asarray(
        (1j * derived_params.u_grid) * fourier_.kz * state[:9]
        if derived_params.u_grid != 0
        else jnp.zeros_like(state[:9])
    )
    cs = gmod.spin_to_phys_combos(
        state[3], state[4], state[5], state[6], state[7], state[8]
    )
    div_r, div_th, div_z = gmod._div_c(*cs, fourier_, flow_)
    vel_div = (
        coef
        * np.asarray(
            jnp.array([div_z, div_r + 1j * div_th, div_r - 1j * div_th])
        )
        + frame[:3]
    )
    d_pd = float(np.max(np.abs(l_off[:3] - vel_div)))
    assert d_pd <= SPLIT_RTOL * scale, (
        f"polymer-divergence reference off by {d_pd:.3e} (scale {scale:.3e})"
    )

    # Linear relaxation in the solver spin basis: -(1 - 3 eps)/Wi
    # (c - I), with I_spin = (c_zz, c_+-) = (1, 2), other components
    # 0 -- and the identity supported at the mean mode only (constant
    # field).
    ident_mm = np.asarray(jnp.where(fourier_.mean_mask, 1.0, 0.0))
    i_spin = np.zeros((6, *state.shape[1:]), dtype=np.asarray(state).dtype)
    i_spin[0] = ident_mm
    i_spin[3] = 2.0 * ident_mm
    # The conformation is slots 3..8 (a pipe state carries the velocity
    # pass's two spin-quad differences after it).
    relax = -faclin * (np.asarray(state[3:9]) - i_spin) + frame[3:]
    conf_scale = float(np.max(np.abs(np.asarray(state[3:9]))))
    d_rel = float(np.max(np.abs(l_off[3:] - relax)))
    assert d_rel <= SPLIT_RTOL * conf_scale, (
        f"linear-relaxation reference off by {d_rel:.3e} (scale {conf_scale})"
    )
    print(
        f"{params.phys.system}: l_bf(mean off) == polymer div + linear relax"
    )


# ── worker (one system, singletons owned by this process) ────────


#: Re = wi/el is derived (no explicit re).
_SPTT = {"el": 20.0, "wi": 20.0}

#: ``system -> case`` (the keys: :func:`_cnab2.worker`).
CASES: dict[str, dict] = {
    "viscoelastic-pipe": {
        "stepper": (
            "dnsjax_lab.geometries.wall_bounded.cylindrical_viscoelastic"
            ":build_viscoelastic_stepper"
        ),
        "phys": _SPTT,
        "geo": {"lx": LX},
        "split_check": _check_viscoelastic_split,
    },
    "dean": {
        "stepper": (
            "dnsjax.geometries.wall_bounded.annular:build_annular_stepper"
        ),
        "geo": {"lx": LX, "lz": 5.0, "eta": 0.5},
    },
    "viscoelastic-dean": {
        "stepper": (
            "dnsjax_lab.geometries.wall_bounded.annular_viscoelastic"
            ":build_viscoelastic_stepper"
        ),
        "phys": _SPTT,
        "geo": {"lx": LX},
        "split_check": _check_viscoelastic_split,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=list(CASES), default=None)
    parser.add_argument("--worker", choices=list(CASES), default=None)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, CASES[args.worker])
        return
    run_cases(__file__, [args.system] if args.system else list(CASES))


if __name__ == "__main__":
    main()
