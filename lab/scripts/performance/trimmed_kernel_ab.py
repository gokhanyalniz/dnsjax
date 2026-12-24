#!/usr/bin/env python3
r"""Would trimmed banded factors speed up the step on a GPU?

The banded factors hold about 40 % structural zeros, and a CPU run
stores and reads them trimmed (``dnsjax.solvers._least_trim``; the
``solvers`` Design notes, "The structural zeros of the factors").  The
Pallas kernel of a GPU run stores them whole and multiplies the zeros.
Its loop is bound by memory bandwidth, so trimming should shorten a
solve and shrink the resident factors, but each sweep then runs two
loops instead of one, and only a GPU can say what is left of the gain.

This script holds the candidate kernel and measures it against the
shipped one, in one process, on the flow and grid the solver's own
flags describe, on one GPU or on several (``--dist.np0``,
``--dist.np1``)::

    .venv/bin/python lab/scripts/performance/trimmed_kernel_ab.py \
        --dist.platform cuda --phys.system plane-couette --phys.re 400 \
        --res.nx 256 --res.ny 129 --res.nz 256

It reports, for ``Lk_op`` and ``Hk_op``:

- the largest difference between the two kernels' solutions, relative
  to the solution, on a random complex right-hand side.  Above
  ``--tol`` the script stops: a kernel that is wrong needs no timing;
- the time of one solve with each, and the factors' size;

and for the whole step (``step.scheme`` as given), from a random
perturbation, the time per step, the memory of the compiled program, and
the difference of the two final states.  Times come from ``--pairs``
alternating pairs, whose order flips from one pair to the next; the
ratio trimmed / whole is given as the median over the pairs with its
range.  Save the full stdout; it is the report.

The candidate is worth shipping if the step's ratio stays below 1 over
its whole range on the grids of interest: a production grid, one with
few modes (which does not fill the GPU), and each geometry, whose
operators differ in number (the pipe solves the most).

``--interpret`` runs both kernels in Pallas' interpret mode on a CPU and
compares their solutions alone: a check of the arithmetic, which says
nothing about time or about the GPU's own code.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import jax
import numpy as np
from jax import Array, lax, shard_map
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P

from dnsjax.bootstrap import (
    configure_jax_platform,
    platform_from_argv,
    resolve_parameters,
)
from dnsjax.parameters import padded_res, params, validate_parameters


def _trimmed_kernel(
    L: Array,
    U: Array,
    L_end: Array,
    U_end: Array,
    b: Array,
    interpret: bool,
) -> Array:
    r"""``dnsjax.solvers._banded_kernel_call`` on trimmed factors.

    The factors as :func:`dnsjax.solvers._trim_factors` cuts them, with
    the kernel's reciprocated diagonal, on a whole-tile mode plane; *b*
    is ``(N, k, Nkz, Nkx)``.  The window of solved rows keeps the full
    half-bandwidth in registers throughout, so the wide rows at each
    sweep's end find what they need; an interior row loads and
    multiplies the entries of its own reach alone.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    N, k, nkz, nkx = b.shape
    p = L_end.shape[1]
    q_l, q_u = L.shape[1], U.shape[1] - 1
    n_l, n_u = L.shape[0], U_end.shape[0]
    bm0 = params.solver.pallas_block_m0
    bm1 = params.solver.pallas_block_m1

    def kernel(l_ref, u_ref, le_ref, ue_ref, b_ref, x_ref):
        zero = jnp.zeros((k, bm0, bm1), b.dtype)

        def forward(ref, first, q):
            def body(j, window):  # window[d] = y[i-p+d]
                i = first + j
                yi = b_ref[i]
                for d in range(q):
                    yi = yi - ref[j, d][None] * window[p - q + d]
                x_ref[i] = yi
                return window[1:] + (yi,)

            return body

        window = lax.fori_loop(0, n_l, forward(l_ref, 0, q_l), (zero,) * p)
        lax.fori_loop(0, N - n_l, forward(le_ref, n_l, p), window)
        if not interpret:
            pltriton.debug_barrier()

        def backward(ref, first, rows, q):
            def body(t, window):  # window[d] = x[i+1+d]
                j = rows - 1 - t
                s = x_ref[first + j]
                for d in range(q):
                    s = s - ref[j, d + 1][None] * window[d]
                xi = s * ref[j, 0][None]
                x_ref[first + j] = xi
                return (xi,) + window[:-1]

            return body

        window = lax.fori_loop(
            0, N - n_u, backward(u_ref, n_u, N - n_u, q_u), (zero,) * p
        )
        lax.fori_loop(0, n_u, backward(ue_ref, 0, n_u, p), window)

    def spec(a: Array) -> pl.BlockSpec:
        return pl.BlockSpec(
            (*a.shape[:2], bm0, bm1), lambda i, j: (0, 0, i, j)
        )

    return pl.pallas_call(
        kernel,
        grid=(nkz // bm0, nkx // bm1),
        in_specs=[spec(a) for a in (L, U, L_end, U_end, b)],
        out_specs=spec(b),
        out_shape=jax.ShapeDtypeStruct(b.shape, b.dtype),
        compiler_params=pltriton.CompilerParams(),
        interpret=interpret,
    )(L, U, L_end, U_end, b)


def _mode_solve(factors: tuple[Array, ...], rhs: Array, interp: bool) -> Array:
    """One operator, one right-hand side ``(N, Nkz, Nkx)``, as shipped."""
    nkz, nkx = rhs.shape[1:]
    pad = [
        (0, 0),
        (0, 0),
        (0, factors[0].shape[2] - nkz),
        (0, factors[0].shape[3] - nkx),
    ]
    b = jnp.pad(jnp.stack([rhs.real, rhs.imag], axis=1), pad)
    x = _trimmed_kernel(*factors, b, interp)[:, :, :nkz, :nkx]
    return lax.complex(x[:, 0], x[:, 1])


def _trimmed_operator(op: object, interpret: bool) -> object:
    """*op*'s twin on trimmed factors, with the same ``solve``.

    *op* is a :class:`dnsjax.solvers.PerModeBandedPallasOperator` in the
    kernel's storage, a stacked one with its families leading.
    """
    from dnsjax.sharding import register_dataclass_pytree, sharding
    from dnsjax.solvers import _least_trim, _row_reach, _trim_factors

    stacked = op.L.ndim == 5
    pairs = [(op.L, op.U)]
    if stacked:  # indexed: iterating an array drops its sharding
        pairs = [(op.L[c], op.U[c]) for c in range(op.L.shape[0])]
    reach = np.max([_row_reach(*pair) for pair in pairs], axis=0)
    trim = _least_trim(*reach, op.half_bandwidth)
    cut = [_trim_factors(*pair, trim) for pair in pairs]
    factors = tuple(
        jnp.stack(part) if stacked else part[0]
        for part in zip(*cut, strict=True)
    )

    @register_dataclass_pytree
    @dataclass
    class TrimmedOperator:
        L: Array
        U: Array
        L_end: Array
        U_end: Array

        def solve(self, rhs: Array, component_axis: int = 0) -> Array:
            ca = component_axis
            arrays = (self.L, self.U, self.L_end, self.U_end)

            def local(arrays_l: tuple[Array, ...], rhs_l: Array) -> Array:
                if rhs_l.ndim == 3:
                    return _mode_solve(arrays_l, rhs_l, interpret)
                return jax.vmap(
                    lambda f, r: _mode_solve(f, r, interpret),
                    in_axes=(0 if stacked else None, ca),
                    out_axes=ca,
                )(arrays_l, rhs_l)

            def spec(a: Array) -> P:
                return P(*(None,) * (a.ndim - 2), sharding.a0, sharding.a1)

            return shard_map(
                local,
                mesh=sharding.mesh,
                in_specs=(jax.tree.map(spec, arrays), spec(rhs)),
                out_specs=spec(rhs),
                check_vma=False,
            )(arrays, rhs)

    return TrimmedOperator(*factors)


def _ab(
    run: dict[str, Callable[[], None]], pairs: int
) -> tuple[dict[str, float], list[float]]:
    """Median seconds of each arm and the pairs' ratios trimmed / whole."""
    for fn in run.values():  # compile, then settle
        fn()
        fn()
    times: dict[str, list[float]] = {name: [] for name in run}
    for pair in range(pairs):
        for name in sorted(run, reverse=bool(pair % 2)):
            start = time.perf_counter()
            run[name]()
            times[name].append(time.perf_counter() - start)
    ratios = [
        t / w for t, w in zip(times["trimmed"], times["whole"], strict=True)
    ]
    return {n: statistics.median(t) for n, t in times.items()}, ratios


def _line(label: str, median: dict[str, float], ratios: list[float]) -> str:
    return (
        f"  {label}: whole {1e3 * median['whole']:.3f} ms, trimmed "
        f"{1e3 * median['trimmed']:.3f} ms, ratio "
        f"{statistics.median(ratios):.3f} "
        f"({min(ratios):.3f} to {max(ratios):.3f})"
    )


def _relative(a: Array, b: Array) -> float:
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


def _jitted_step(mod: object, name: str) -> tuple[Callable, object, object]:
    """The jitted step behind the flow module's bound *name*."""
    fn = getattr(mod, name)
    cells = (c.cell_contents for c in fn.__closure__)
    bound = dict(zip(fn.__code__.co_freevars, cells, strict=True))
    return bound[f"_{name}_jit"], bound["fourier"], bound["flow"]


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Trimmed against whole banded factors in the kernel."
    )
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument(
        "--steps", type=int, default=10, help="time steps per timed block"
    )
    ap.add_argument("--tol", type=float, default=1e-11)
    ap.add_argument(
        "--interpret",
        action="store_true",
        help="compare the solutions on a CPU, in interpret mode",
    )
    args, solver_args = ap.parse_known_args()

    resolve_parameters(solver_args, toml_path=False)
    validate_parameters()
    padded_res.set_padded_resolution(params)
    configure_jax_platform(
        platform_from_argv(),
        double_precision=params.res.double_precision,
    )

    import dnsjax.solvers as solvers
    from dnsjax.flows.registry import spec_for
    from dnsjax.sharding import sharding

    if args.interpret:
        solvers._force_kernel_path = solvers._force_interpret = True
    elif not solvers._kernel_path():
        raise SystemExit("needs a GPU run's kernel, or --interpret")
    if params.solver.backend != "pallas":
        raise SystemExit("needs solver.backend 'pallas'")
    spec = spec_for(params.phys.system)
    if spec.geometry == "triply-periodic":
        raise SystemExit("the triply periodic flows solve no banded system")
    mod = importlib.import_module(spec.flow_module)
    if params.step.scheme == "cnab2":
        step, fourier, whole = _jitted_step(mod, "step_cnab2")
    else:
        step, fourier, whole = _jitted_step(mod, "predict_and_fully_correct")
    trimmed = copy.copy(whole)
    for name in ("Lk_op", "Hk_op"):
        op = _trimmed_operator(getattr(whole, name), args.interpret)
        setattr(trimmed, name, op)
    flows = {"whole": whole, "trimmed": trimmed}
    print(
        f"{params.phys.system}, {params.step.scheme}, grid "
        f"{params.res.nx} x {params.res.ny} x {params.res.nz} (internal "
        f"order), fd_order {params.res.fd_order}, tile "
        f"{params.solver.pallas_block_m0} x {params.solver.pallas_block_m1}, "
        f"{jax.devices()[0].device_kind}, JAX {jax.__version__}"
    )

    worst = 0.0
    solve = jax.jit(lambda op, r, ca: op.solve(r, ca), static_argnums=2)
    for name in ("Lk_op", "Hk_op"):
        ops = {arm: getattr(flow, name) for arm, flow in flows.items()}
        n_op = ops["whole"].L.shape[0] if ops["whole"].L.ndim == 5 else 1
        shape = (params.res.ny, sharding.nz_spec, sharding.nx_spec)
        where = sharding.spec_scalar_shard
        if n_op > 1:
            shape = (shape[0], n_op, *shape[1:])
            where = P(None, None, sharding.a0, sharding.a1)
        rng = np.random.default_rng(1)
        rhs = sharding.distribute(
            (rng.standard_normal((*shape, 2)) @ np.array([1.0, 1j])).astype(
                sharding.complex_type
            ),
            where,
        )
        x = {arm: solve(op, rhs, 1) for arm, op in ops.items()}
        diff = _relative(x["trimmed"], x["whole"])
        worst = max(worst, diff if np.isfinite(diff) else np.inf)
        size = {
            arm: sum(a.nbytes for a in jax.tree.leaves(op)) / 2**20
            for arm, op in ops.items()
        }
        print(
            f"{name} ({n_op} operator(s)): largest relative difference "
            f"{diff:.1e}; factors whole {size['whole']:.1f} MiB, trimmed "
            f"{size['trimmed']:.1f} MiB"
        )
        if args.interpret or worst > args.tol:
            continue
        arms = {
            arm: lambda op=op, rhs=rhs: jax.block_until_ready(
                solve(op, rhs, 1)
            )
            for arm, op in ops.items()
        }
        print(_line("solve", *_ab(arms, args.pairs)))
    if worst > args.tol:
        print(f"FAILED: the kernels differ by {worst:.1e} > {args.tol:.0e}")
        return 1
    if args.interpret:
        return 0

    from dnsjax.ic.random_field import generate_random_state

    init = params.init
    start = generate_random_state(
        0.1,
        init.random_smoothness,
        init.random_wall_smoothness,
        init.random_wall_confinement,
        1,
    )
    start = getattr(mod, "to_solver_basis", lambda s: s)(start)
    n_history = spec.n_components if params.step.scheme == "cnab2" else 0
    # The step donates its input: one state per arm.
    live = {
        arm: (start + 0, *([jnp.zeros_like(start[:n_history])][:n_history]))
        for arm in flows
    }
    for arm, flow in flows.items():
        m = step.lower(*live[arm], fourier, flow).compile().memory_analysis()
        print(
            f"step, {arm}: arguments "
            f"{m.argument_size_in_bytes / 2**20:.1f} MiB, temporaries "
            f"{m.temp_size_in_bytes / 2**20:.1f} MiB"
        )

    def advance(arm: str) -> None:
        for _ in range(args.steps):
            out = step(*live[arm], fourier, flows[arm])
            live[arm] = out[: len(live[arm])]
        jax.block_until_ready(live[arm])

    median, ratios = _ab(
        {arm: lambda arm=arm: advance(arm) for arm in flows}, args.pairs
    )
    median = {arm: t / args.steps for arm, t in median.items()}
    print(_line("step", median, ratios))
    diff = _relative(live["trimmed"][0], live["whole"][0])
    print(f"  final states differ by {diff:.1e} of the largest value")
    return 0


if __name__ == "__main__":
    sys.exit(main())
