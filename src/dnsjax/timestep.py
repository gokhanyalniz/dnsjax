r"""Predictor-corrector time integration factory.

Provides :func:`make_stepper`, which builds the JIT-compiled stepping
functions from flow-specific callables -- ``predict_and_fully_correct``
(the fused corrector loop) and ``step_cnab2``, each with an optional
measured variant.  The overall iteration structure (Euler predictor +
iterative Crank-Nicolson corrector, Willis 2017) is shared across all
flow types; only the RHS evaluation, Helmholtz solve, and norm
computation differ.  With *l_bf_fn* provided and
``step.split_corrector`` enabled (an opt-in, default off), the fused
corrector runs in split form (``_split_core``): the linear coupling
iterates FFT-free between full-RHS refreshes.
``step.corrector_iterations`` (also opt-in, default 0) replaces both
correctors' dynamic loop with a static-trip-count one, which is what
makes a step reverse-differentiable.

For triply-periodic flows the Helmholtz solve is algebraic (pointwise
multiply by ``ldt_1``, ``ildt_2``).  For wall-bounded flows it is a
matrix solve per Fourier mode, ordered by the geometry's own
influence-matrix pass: by default (``res.consistent_imm``) that pass
advances the wall-normal velocity and vorticity and reconstructs the
tangential pair with no pressure at all, while the legacy primitive
one solves the wall-normal velocity, then a pressure, then updates all
three components.  Either way this module never inspects the state's
components -- see ``_imm_iteration`` in each geometry.

Design notes
------------
**Re-deriving the curl in ``l_bf_fn``.**  Under
``step.implicit_mean_coupling`` (the default), ``l_bf_fn(state)``
re-derives the spectral curl (and, in the cylindrical and annular
geometries, the `$u_\pm$` conversion) that ``get_rhs_fn(state)`` built
for the same state, for its mean-flow part.  This costs nothing: both
live in one jit scope on the same input, and XLA's
common-subexpression elimination merges the identical subgraphs --
verified on the optimized HLO under either ``solver.wall_normal_matvec``
(Cartesian, pipe and annular: the pair compiles to one curl `$D_1$`
GEMM, or one stencil, not two) -- so no fused ``get_rhs`` + ``l_bf``
contract is needed.  With the mean coupling off, ``l_bf_fn`` forms no
curl at all: its base-flow coupling is pointwise in `$y$`.

**The cnab2 fallback.**  The FFT-free base-flow-coupling corrector of
``cnab2`` is a Picard iteration whose contraction rate reaches 1 once
``c dt |k . (U - U_grid)|``, the base flow's advection at the resolved
wavenumbers, approaches 1; it then fails to reach
``corrector_tolerance`` within ``max_corrector_iterations``.  Measured
on plane Couette (``Re = 330``, a ``5 x 2 x 5`` box at
``32 x 48 x 32``, a random IC of amplitude ``1e-3``, the corrector to
``1e-12`` within 60 iterations): 5, 9, 14, 23 and 45 iterations per
step at ``dt`` 0.02, 0.04, 0.06, 0.08 and 0.1 (a base-flow CFL of
0.64 at 0.1), and no convergence from ``dt = 0.12``, where
``c dt k_x U`` reaches 1.13 at the highest resolved `$k_x$`.  The
rotational form of the coupling (rejected: the
:mod:`dnsjax.geometries.wall_bounded._base` Design notes, "The
base-flow coupling's form") needs the same counts: the corrector
iterates the advection both share once the pressure elimination has
removed the gradient.  The step is then redone with the full
iterative-CN corrector (``_step_core``, reusing the RHS already
evaluated at `$u^n$`), deliberately the *unsplit* one: the split
corrector's coupling tail is the same Picard iteration that failed.
``lax.cond`` runs that branch, and its extra FFTs, only on the hard
steps, so the one-FFT path is unchanged elsewhere.  It does not lift
the coupling corrector's own limit: the iterative-CN corrector
iterates the same advection, and in the runs above it fails from the
same ``dt`` with the same error.  Nor does it cover the
explicit-``N_nl`` advective stability limit that every
explicit-nonlinear scheme shares, which is what bounds ``dt`` for a
strongly non-normal base flow such as counter-rotating
Taylor-Couette: there the corrector converges cleanly and the remedy
is a smaller ``dt`` or ``iterative-cn`` (the ``TimeStepping``
docstring in :mod:`dnsjax.parameters`).
"""

from collections.abc import Callable

import jax.lax
from jax import Array, jit
from jax import numpy as jnp

from .parameters import params


def make_stepper(
    get_rhs_fn: Callable[..., Array],
    predict_fn: Callable[..., Array],
    correct_fn: Callable[..., tuple[Array, Array]],
    norm_fn: Callable[..., Array],
    get_rhs_measured_fn: Callable[..., tuple[Array, dict[str, Array]]]
    | None = None,
    l_bf_fn: Callable[..., Array] | None = None,
    finalize_fn: Callable[..., Array] | None = None,
    step_scales_fn: Callable[..., tuple[Array, Array]] | None = None,
) -> tuple[
    Callable[..., tuple[Array, Array, Array, dict[str, Array]]],
    Callable[..., tuple[Array, Array, Array, dict[str, Array], dict]] | None,
    Callable[..., tuple[Array, Array, Array, Array, dict[str, Array]]],
    Callable[..., tuple[Array, Array, Array, Array, dict[str, Array], dict]]
    | None,
]:
    r"""Build the JIT-compiled predictor-corrector stepping functions.

    The returned functions close over the flow-specific callables and
    take the precomputed data (wavenumbers, time-stepping coefficients,
    base flow) as trailing pytree arguments on every call -- the
    family's ``fourier`` and ``flow`` objects, which the binding layer
    passes (``_base.build_wall_bounded_stepper``,
    ``triply_periodic.build_triply_periodic_stepper``): a global array
    must reach a jitted function as an argument, never through a
    closure (:func:`dnsjax.sharding.register_dataclass_pytree`).

    **Basis contract.** This module never inspects a state's
    components, and it must not: the geometries are free to carry the
    state in a solver basis (the cylindrical/annular `$u_\pm$`, a
    carried tensor's spin components).  Their RHS comes back in that basis too
    -- a geometry converts to the physical triad only around its own
    FFTs, because the real FFT needs per-component Hermitian symmetry
    -- but only the geometry knows which basis and which slots an
    array holds.  What makes that safe is that every place the stepper
    combines arrays it combines **state with state or RHS with RHS,
    never one with the other**; the geometry's ``correct_fn`` owns the
    only crossing.  A state may even carry trailing slots its RHS has
    no counterpart for at all -- the pipe family's carried spin-quad
    differences (``_cylindrical_stepping._imm_iteration_vw``) -- under
    the same rule, which is also why a cnab2 carry is seeded RHS-shaped
    (``zeros_like(state[:n_components])``, the flow's physical count).
    A future ``state + rhs`` line here would break those paths
    silently, with correct shapes and dtypes throughout.

    Parameters
    ----------
    get_rhs_fn:
        ``state -> rhs_no_lapl``.  The explicit right-hand side
        without the viscous Laplacian: the nonlinear term, projected
        divergence-free by the triply-periodic geometry and left to
        the influence-matrix pass by the wall-bounded ones.
    predict_fn:
        ``(state, rhs_no_lapl) -> prediction_state``.  Euler predictor
        step (flow-specific Helmholtz solve).
    correct_fn:
        ``(state_prev, prediction_state, rhs_prev, rhs_next) ->
        (prediction_state_new, correction, aux)``.
        Crank-Nicolson corrector step.  *aux* is a dict of 0-d
        **corrector-side diagnostics** -- scalars that exist only
        inside the implicit solve and cannot be recovered from the
        accepted state afterwards.  Its keys are fixed at trace time
        by the geometry (so the dict is a static pytree structure the
        loop carries verify against), and it is ``{}`` for a geometry
        with nothing to report -- a *leafless* pytree, hence free.  The
        one current user is the mean-mode driving a wall-bounded flow
        applies under ``phys.driving = "constant_bulk_velocity"`` or
        ``phys.block_mean_spanwise_velocity``: the body force
        `$-\partial p'/\partial s$` whose rank-1 correction zeroes the
        perturbation bulk (see each geometry's bulk correction and
        ``__main__``'s ``stats.dat`` column).  Only the **accepted**
        (converged) correction's *aux* survives a step.
    norm_fn:
        ``correction -> error``.  Convergence norm (L2 norm of the
        correction vector).
    get_rhs_measured_fn:
        Optional ``state -> (rhs_no_lapl, measurements)`` variant
        of *get_rhs_fn* that also returns a dict of physical-space
        measurements (see :mod:`dnsjax.measurements`).
    l_bf_fn:
        Optional ``state -> l_bf`` giving the *linear* coupling --
        the base-flow coupling ``-(U . grad) u' - (u' . grad) U``, the
        moving-frame term and, per ``step.implicit_mean_coupling``,
        the instantaneous mean-flow coupling -- evaluated **without**
        any FFT (spectral/matrix-free).  When provided,
        ``step_cnab2`` advances the remainder
        ``get_rhs_fn - l_bf_fn``, the self-advection ``u' x omega'``
        (less its mean part under the mean coupling), explicitly (AB2)
        while treating ``l_bf_fn`` implicitly (Crank-Nicolson) via an
        FFT-free corrector -- used by the wall-bounded flows, so that
        the base flow's advection ``-i (k . U) u'`` sets no explicit
        CFL limit -- and, with the opt-in ``step.split_corrector``
        (default off), ``predict_and_fully_correct(_measured)``
        likewise split their ``iterative-cn`` corrector around it
        (``_split_core``; ``step.split_corrector = False`` restores the
        unsplit corrector exactly).  When ``None`` (triply-periodic)
        ``step_cnab2`` is the plain explicit-AB2 step and the corrector
        is always unsplit.
    finalize_fn:
        Optional ``(state, *args) -> state`` applied **once** to the
        accepted state of every completed step -- at the end of
        ``predict_and_fully_correct(_measured)`` and
        ``step_cnab2(_measured)`` (after the fallback ``lax.cond``),
        inside the step's jit scope.  Triply-periodic flows pass their
        post-step divergence projection + mean-mode zeroing here so it
        fuses with the step (no separate dispatch, one fewer
        state-sized read/write pass); wall-bounded flows pass ``None``
        (their continuity handling lives inside the IMM -- and a
        state-side finalize projection is unstable there,
        which is why exact wall-bounded continuity is a *scheme*
        rather than a post-step fix; see the
        ``cartesian._imm_iteration`` docs), which leaves their traces
        unchanged.
    step_scales_fn:
        Optional ``(*args) -> (dt, kappa)`` returning the current
        time step and the Adams-Bashforth step ratio
        `$\kappa = \Delta t_n / \Delta t_{n-1}$` as 0-d arrays.  The
        geometry builders read the ``flow.dt`` / ``flow.ab2_kappa``
        pytree leaves, so ``step.adaptive`` can change both between
        calls without retracing.  The AB2 forcing becomes the
        variable-step `$(1 + \kappa/2)\,N^n - (\kappa/2)\,N^{n-1}$`
        (second order for any `$\kappa$`, exactly
        `$\tfrac{3}{2}/\tfrac{1}{2}$` at `$\kappa = 1$`), and the split
        corrector's tail-entry gain uses the live ``dt``.  ``None``
        (the default) freezes both at ``params.step.dt`` / ``1`` -- the
        constant-dt behaviour, bit-identical to the literal `$3/2$`,
        `$1/2$` weights.

    Returns
    -------
    predict_and_fully_correct:
        Fused predict + corrector loop in a single JIT scope
        via ``lax.while_loop`` (a static-trip-count ``lax.fori_loop``
        under ``step.corrector_iterations``).  Signature:
        ``state -> (prediction_state, error, num_c, aux)``, *aux*
        being the converged correction's diagnostics (see
        *correct_fn*).  Under the split corrector (*l_bf_fn* with
        ``step.split_corrector``) the converged CN fixed point and the
        ``error``/``num_c`` semantics are the unsplit corrector's
        (``_split_core``).
        **Donates** *state* (the main-loop rebind pattern
        ``state, ... = step(state, ...)``); a caller that reuses
        its state afterwards -- e.g. a warm-up call -- must pass
        ``jnp.copy(state)``.
    predict_and_fully_correct_measured:
        As ``predict_and_fully_correct``, but the step's first
        RHS evaluation (at the accepted state `$u^n$`) also
        computes the physical-space measurements.  Signature:
        ``state -> (prediction_state, error, num_c, aux,
        measurements)`` -- *measurements* stays last, so a
        ``*_, meas`` unpack is unaffected.  Donates *state* like
        ``predict_and_fully_correct``.  ``None`` when
        *get_rhs_measured_fn* is not given.
    step_cnab2:
        One CN/AB2 step (Crank-Nicolson viscous + explicit 2nd-order
        Adams-Bashforth nonlinear, **one FFT/step** either way),
        selected by ``step.scheme == "cnab2"``.  Signature:
        ``(state, carry) -> (state_next, carry, error, num_c, aux)``;
        the caller carries ``carry`` back unchanged.
        **Donates** *state* and *carry* (both are rebound by the main
        loop); callers that reuse either afterwards must pass copies.
        What ``carry``, ``error`` and ``num_c`` hold with and without
        *l_bf_fn*: its docstring below.
    step_cnab2_measured:
        As ``step_cnab2``, but its first RHS evaluation (at `$u^n$`)
        also returns the physical-space measurements.  Signature:
        ``(state, carry) -> (state_next, carry, error, num_c, aux,
        measurements)``.  ``None`` when *get_rhs_measured_fn* is not
        given.
    """

    if step_scales_fn is not None:
        _step_scales = step_scales_fn
    else:
        # Constant-dt fallback for direct callers without the flow
        # leaves (e.g. the transient-growth probe stepper): trace-time
        # constants that XLA folds to the classic 3/2, 1/2 weights.
        def _step_scales(*args: object) -> tuple[Array, Array]:
            return jnp.asarray(params.step.dt), jnp.ones(())

    # Fixed corrector count (``step.corrector_iterations``; 0 = iterate
    # to tolerance), read once here like the core selection below: the
    # geometry builders run after the configuration is final.  The
    # static-trip-count ``fori_loop`` lowers to a ``scan`` and so
    # reverse-differentiates (the ``TimeStepping`` docstring).
    _n_fixed: int = params.step.corrector_iterations

    def _finalized(state: Array, *args) -> Array:
        """Apply *finalize_fn* to an accepted step output.

        Identity (trace-time branch, zero ops) when no finalizer is
        configured, so wall-bounded traces are unchanged.
        """
        if finalize_fn is None:
            return state
        return finalize_fn(state, *args)

    def _step_core(
        state: Array, rhs_prev: Array, *args
    ) -> tuple[Array, Array, Array, dict[str, Array]]:
        """Predictor + corrector loop, given the RHS at `$u^n$`.

        Uses ``lax.while_loop`` so that the corrector convergence
        check stays on-device, eliminating per-iteration
        GPU-to-CPU synchronization.  Under
        ``step.corrector_iterations = n > 0`` the same body runs a
        fixed ``n - 1`` times in a ``lax.fori_loop`` instead (the
        first correction is already outside the loop), so ``num_c``
        is the constant ``n - 1`` and ``error`` is a diagnostic
        rather than a convergence verdict.
        """
        prediction = predict_fn(state, rhs_prev, *args)

        rhs_next = get_rhs_fn(prediction, *args)
        prediction, correction, aux = correct_fn(
            state, prediction, rhs_prev, rhs_next, *args
        )
        error = norm_fn(correction, *args)

        tol = params.step.corrector_tolerance
        max_c = params.step.max_corrector_iterations

        def cond_fn(carry):
            _, _, err, c, _ = carry
            return jnp.logical_and(err > tol, c < max_c)

        def body_fn(carry):
            pred, rhs_p, _, c, _ = carry
            rhs_n = get_rhs_fn(pred, *args)
            pred, corr, aux_j = correct_fn(state, pred, rhs_p, rhs_n, *args)
            return pred, rhs_p, norm_fn(corr, *args), c + 1, aux_j

        init = (prediction, rhs_prev, error, jnp.int32(0), aux)
        if _n_fixed:
            prediction, _, error, num_c, aux = jax.lax.fori_loop(
                0, _n_fixed - 1, lambda _i, carry: body_fn(carry), init
            )
        else:
            prediction, _, error, num_c, aux = jax.lax.while_loop(
                cond_fn, body_fn, init
            )
        return prediction, error, num_c, aux

    def _split_core(
        state: Array, rhs_prev: Array, *args
    ) -> tuple[Array, Array, Array, dict[str, Array]]:
        r"""Split corrector: FFT-free coupling tail + full refreshes.

        Same CN fixed point as ``_step_core``, reorganized so the
        corrector iterations driven by the *linear* coupling
        ``l_bf_fn`` (base-flow coupling + frame term + -- per
        ``step.implicit_mean_coupling`` -- the instantaneous
        mean-flow coupling) cost no Fourier transform.  Each outer
        iteration first converges the coupling for the frozen pure
        self-advection `$N_{nl} = \text{get\_rhs} - \text{l\_bf}$`
        (the ``_cnab2_lbf_core`` iteration with `$N_{nl}$` in place
        of the AB2 forcing), then refreshes the full RHS once and
        corrects.

        The coupling tail's entry test is *cheap*: an implicit solve
        is launched only while the coupling estimate still moves the
        state -- `$c\,\Delta t\,\|l_{bf}(u_j) - l_{bf}(u_{j-1})\| >
        \text{tol}$` (the CN correction weights the implicit RHS
        estimate by *c* and its Helmholtz inverse is bounded by
        `$\Delta t$`, so this bounds the correction the new coupling
        estimate could induce).  A fluctuation-driven outer iteration
        therefore adds one ``l_bf_fn`` evaluation and one norm,
        **not** an extra Helmholtz/IMM solve.  The tail test only
        routes work (tail solve vs outer refresh): acceptance is
        always the outer fresh-RHS correction, so ``error`` /
        ``num_c`` keep their unsplit meaning (last full-refresh
        correction norm / extra FFT evaluations), and a step whose
        first correction already meets tolerance never enters the
        loop -- 2 FFT evaluations, exactly the unsplit path.

        A split corrector that fails to reach tolerance redoes the
        step with the unsplit ``_step_core`` (``lax.cond``, stdout
        diagnostic), pinning the worst case to the unsplit
        corrector's behaviour.
        """
        prediction = predict_fn(state, rhs_prev, *args)

        # First correction, exactly as the unsplit corrector; also
        # form the frozen self-advection remainder and keep the
        # coupling at the same iterate.  ``l_bf_fn`` re-derives the
        # curl ``get_rhs_fn`` built, at no cost (Design notes).
        rhs_next = get_rhs_fn(prediction, *args)
        l_prev = l_bf_fn(prediction, *args)
        nnl = rhs_next - l_prev
        prediction, correction, aux = correct_fn(
            state, prediction, rhs_prev, rhs_next, *args
        )
        error = norm_fn(correction, *args)

        tol = params.step.corrector_tolerance
        max_c = params.step.max_corrector_iterations
        # Gain of one correction w.r.t. its implicit RHS estimate;
        # the live dt (a flow leaf under ``step.adaptive``).
        dt_n, _ = _step_scales(*args)
        cdt = params.step.implicitness * dt_n

        def inner_cond(icarry):
            _, _, delta, ic = icarry
            return jnp.logical_and(delta > tol, ic < max_c)

        def outer_cond(carry):
            _, _, _, err, c, _ = carry
            return jnp.logical_and(err > tol, c < max_c)

        def outer_body(carry):
            # ``l_prev_k`` is the coupling used by the last correction
            # (invariant kept below), so ``delta`` measures how much
            # the coupling estimate has moved since that correction.
            pred, nnl_k, l_prev_k, _err, c, _aux = carry

            def inner_body(icarry):
                ipred, l_i, _, ic = icarry
                # The tail's ``aux`` is dropped: acceptance is always the
                # outer fresh-RHS correction below, so that is the one
                # whose corrector-side diagnostics describe the step.
                ipred, _, _ = correct_fn(
                    state, ipred, rhs_prev, nnl_k + l_i, *args
                )
                l_next = l_bf_fn(ipred, *args)
                delta = cdt * norm_fn(l_next - l_i, *args)
                return ipred, l_next, delta, ic + 1

            # FFT-free coupling tail: converge l_bf for the frozen
            # self-advection, solving only while the coupling still
            # moves the state.
            l_new = l_bf_fn(pred, *args)
            delta0 = cdt * norm_fn(l_new - l_prev_k, *args)
            pred, l_last, _, _ = jax.lax.while_loop(
                inner_cond, inner_body, (pred, l_new, delta0, jnp.int32(0))
            )
            # One full refresh + correction: the outer convergence
            # check (and the reported error) always sees a fresh RHS.
            # ``l_last`` is the coupling at the refresh state, so the
            # remainder costs no extra ``l_bf_fn`` evaluation.
            rhs_k = get_rhs_fn(pred, *args)
            nnl_k = rhs_k - l_last
            pred, corr, aux_k = correct_fn(state, pred, rhs_prev, rhs_k, *args)
            return pred, nnl_k, l_last, norm_fn(corr, *args), c + 1, aux_k

        init = (prediction, nnl, l_prev, error, jnp.int32(0), aux)
        prediction, _, _, error, num_c, aux = jax.lax.while_loop(
            outer_cond, outer_body, init
        )

        def _fallback(_):
            jax.debug.print(
                "iterative-cn: split corrector did not converge "
                "(err={e:.2e} after {c} it); redoing the step with "
                "the unsplit corrector.",
                e=error,
                c=num_c,
            )
            return _step_core(state, rhs_prev, *args)

        def _keep(_):
            return prediction, error, num_c, aux

        return jax.lax.cond(error > tol, _fallback, _keep, None)

    # Corrector core for predict_and_fully_correct(_measured): the
    # split corrector needs the FFT-free coupling (wall-bounded) and
    # is gated by ``step.split_corrector`` -- an A/B knob, see the
    # ``TimeStepping`` docstring.  Resolved at construction time, like
    # ``_n_fixed``.
    if l_bf_fn is not None and params.step.split_corrector:
        _fully_correct_core = _split_core
    else:
        _fully_correct_core = _step_core

    @jit(donate_argnums=0)
    def predict_and_fully_correct(
        state: Array, *args
    ) -> tuple[Array, Array, Array, dict[str, Array]]:
        """Predict + all corrector iterations in one JIT scope.

        The corrector is ``_fully_correct_core``, split or unsplit
        (above).  *state* is donated: the output state may reuse its
        buffer (one field-sized allocation saved per step in the main
        loop).  Callers that keep using their input must pass a copy
        (see the ``__main__`` warm-up calls).
        """
        rhs_prev = get_rhs_fn(state, *args)
        prediction, error, num_c, aux = _fully_correct_core(
            state, rhs_prev, *args
        )
        return _finalized(prediction, *args), error, num_c, aux

    if get_rhs_measured_fn is None:
        predict_and_fully_correct_measured = None
    else:

        @jit(donate_argnums=0)
        def predict_and_fully_correct_measured(
            state: Array, *args
        ) -> tuple[Array, Array, Array, dict[str, Array], dict[str, Array]]:
            """Fused step that also measures physical-space data.

            The measurements come from the step's first RHS
            evaluation, i.e. from the accepted state `$u^n$`
            (outside the corrector loop).  *state* is donated
            (warm-up callers pass a copy).
            """
            rhs_prev, measurements = get_rhs_measured_fn(state, *args)
            prediction, error, num_c, aux = _fully_correct_core(
                state, rhs_prev, *args
            )
            return (
                _finalized(prediction, *args),
                error,
                num_c,
                aux,
                measurements,
            )

    def _cnab2_lbf_core(
        state: Array, nnl_prev: Array, full_rhs: Array, *args
    ) -> tuple[Array, Array, Array, Array, dict[str, Array]]:
        r"""CN/AB2 body with implicit base-flow coupling.

        Splits the nonlinear RHS ``full_rhs = get_rhs_fn(u^n)`` into
        the FFT-free base-flow coupling ``L_bf`` and the pure
        self-advection ``N_nl = full_rhs - L_bf``.  ``N_nl`` is
        advanced explicitly (variable-step AB2 forcing
        `$(1 + \kappa/2)\,N_{nl}^n - (\kappa/2)\,N_{nl}^{n-1}$` with
        `$\kappa = \Delta t_n/\Delta t_{n-1}$` from
        *step_scales_fn*, fixed across the loop); the
        linear ``L_bf`` is made implicit (Crank-Nicolson) by an
        **FFT-free** corrector that re-evaluates only ``l_bf_fn`` each
        iteration -- a converged linear corrector is the exact
        CN-implicit ``L_bf`` solve.  Returns
        ``(state_next, N_nl^n, error, num_c, aux)``, *aux* as in
        :func:`make_stepper`'s *correct_fn*.

        Under ``step.corrector_iterations = n > 0`` the coupling
        corrector runs a fixed ``n - 1`` iterations in a
        ``lax.fori_loop`` and the non-contraction fallback below is
        not traced at all (see the ``TimeStepping`` docstring).
        """
        # ``l_bf_fn`` re-derives the curl ``get_rhs_fn`` built for
        # ``full_rhs``, at no cost (Design notes).
        l_n = l_bf_fn(state, *args)
        nnl_n = full_rhs - l_n
        _, kappa = _step_scales(*args)
        f_ab2 = (1.0 + 0.5 * kappa) * nnl_n - (0.5 * kappa) * nnl_prev
        rhs_prev = f_ab2 + l_n  # effective RHS R(u) = F_ab2 + L_bf(u), at u^n

        tol = params.step.corrector_tolerance
        max_c = params.step.max_corrector_iterations

        prediction = predict_fn(state, rhs_prev, *args)
        rhs_next = f_ab2 + l_bf_fn(prediction, *args)
        prediction, correction, aux = correct_fn(
            state, prediction, rhs_prev, rhs_next, *args
        )
        error = norm_fn(correction, *args)

        def cond_fn(carry):
            _, err, c, _ = carry
            return jnp.logical_and(err > tol, c < max_c)

        def body_fn(carry):
            pred, _, c, _ = carry
            rhs_n = f_ab2 + l_bf_fn(pred, *args)
            pred, corr, aux_j = correct_fn(state, pred, rhs_prev, rhs_n, *args)
            return pred, norm_fn(corr, *args), c + 1, aux_j

        if _n_fixed:
            # Fixed count: run the body ``n - 1`` times and stop.  The
            # ``error > tol`` fallback below is dropped -- with a fixed
            # count that test no longer means "the corrector failed",
            # and taking it would trace a second corrector (plus its
            # ``jax.debug.print``) into the differentiated graph.
            prediction, error, num_c, aux = jax.lax.fori_loop(
                0,
                _n_fixed - 1,
                lambda _i, carry: body_fn(carry),
                (prediction, error, jnp.int32(0), aux),
            )
            return _finalized(prediction, *args), nnl_n, error, num_c, aux

        prediction, error, num_c, aux = jax.lax.while_loop(
            cond_fn, body_fn, (prediction, error, jnp.int32(0), aux)
        )

        # A coupling corrector that fails to contract redoes this step
        # with the unsplit iterative-CN corrector, on the hard steps
        # only (Design notes: "The cnab2 fallback").
        def _fallback(_):
            jax.debug.print(
                "cnab2: base-flow-coupling corrector did not converge "
                "(err={e:.2e} after {c} it); using iterative-cn this step.",
                e=error,
                c=num_c,
            )
            return _step_core(state, full_rhs, *args)

        def _keep(_):
            return prediction, error, num_c, aux

        prediction, error, num_c, aux = jax.lax.cond(
            error > tol, _fallback, _keep, None
        )
        return _finalized(prediction, *args), nnl_n, error, num_c, aux

    _zero_err = jnp.zeros(())
    _zero_c = jnp.int32(0)
    # The corrector-side ``aux`` of the explicit-AB2 branch below, which
    # runs no corrector: empty, a *leafless* pytree, so free in a loop
    # carry or a ``lax.cond`` branch (*correct_fn* above).
    _no_aux: dict[str, Array] = {}

    @jit(donate_argnums=(0, 1))
    def step_cnab2(
        state: Array, carry: Array, *args
    ) -> tuple[Array, Array, Array, Array, dict[str, Array]]:
        r"""One CN/AB2 step (``step.scheme == "cnab2"``).

        Crank-Nicolson viscous + 2nd-order Adams-Bashforth explicit
        nonlinear, **one FFT/step** (the single expensive nonlinear
        transform).  ``carry`` is threaded by the caller (feed the
        returned ``carry`` back unchanged).  The returned ``carry`` is
        independent of the ``carry`` argument (it is `$N_{nl}(u^n)$`
        with *l_bf_fn*, `$N(u^n)$` without, recomputed from *state*
        alone), so the caller can prime it with
        a discarded ``step_cnab2(state_0, zeros)`` call and take the
        *first* integration step with ``iterative-cn`` (the
        ``__main__`` bootstrap) -- no forward-Euler start is involved.
        Returns ``(state_next, carry, error, num_c, aux)``, *aux* as in
        :func:`make_stepper`'s *correct_fn* (``{}`` without a
        corrector).  *state* and *carry* are both donated (callers
        reusing either pass copies).

        With *l_bf_fn* (wall-bounded) the base-flow coupling is made
        implicit via an FFT-free corrector loop (``_cnab2_lbf_core``),
        whose iteration count and final correction norm are ``num_c``
        and ``error``; ``carry`` is the self-advection RHS
        `$N_{nl}^{n-1} = (u' \times \omega')^{n-1}$`.  Without it
        (triply-periodic) this is the plain explicit-AB2 step
        ``predict_fn(u, F)`` with
        `$F = (1 + \kappa/2)\,N^n - (\kappa/2)\,N^{n-1}$`
        (`$\kappa = \Delta t_n/\Delta t_{n-1}$`, see *step_scales_fn*);
        ``carry`` is the full nonlinear RHS `$N^{n-1}$` and there is no
        corrector (``error = 0``, ``num_c = 0``).

        **Memory**: cnab2 is a *throughput* optimization (1 vs
        `$2 + c$` FFT evaluations per step), not a peak-memory one --
        it carries one extra state-sized array (``carry``) across
        steps, and for wall-bounded flows the compiled step still
        reserves buffers for the ``lax.cond`` iterative-cn fallback
        branch (XLA allocates the max over branches), so its allocated
        peak is about the iterative-cn step's.
        """
        full_rhs = get_rhs_fn(state, *args)
        if l_bf_fn is None:
            _, kappa = _step_scales(*args)
            forcing = (1.0 + 0.5 * kappa) * full_rhs - (0.5 * kappa) * carry
            state_next = predict_fn(state, forcing, *args)
            return (
                _finalized(state_next, *args),
                full_rhs,
                _zero_err,
                _zero_c,
                _no_aux,
            )
        return _cnab2_lbf_core(state, carry, full_rhs, *args)

    if get_rhs_measured_fn is None:
        step_cnab2_measured = None
    else:

        @jit(donate_argnums=(0, 1))
        def step_cnab2_measured(
            state: Array, carry: Array, *args
        ) -> tuple[
            Array, Array, Array, Array, dict[str, Array], dict[str, Array]
        ]:
            """CN/AB2 step that also returns physical-space measurements.

            The measurements come from the step's first RHS evaluation
            (at `$u^n$`) and are returned last.  *state* and *carry* are
            donated (warm-up callers pass copies).
            """
            full_rhs, measurements = get_rhs_measured_fn(state, *args)
            if l_bf_fn is None:
                _, kappa = _step_scales(*args)
                forcing = (1.0 + 0.5 * kappa) * full_rhs - (
                    0.5 * kappa
                ) * carry
                state_next = predict_fn(state, forcing, *args)
                return (
                    _finalized(state_next, *args),
                    full_rhs,
                    _zero_err,
                    _zero_c,
                    _no_aux,
                    measurements,
                )
            out = _cnab2_lbf_core(state, carry, full_rhs, *args)
            return (*out, measurements)

    return (
        predict_and_fully_correct,
        predict_and_fully_correct_measured,
        step_cnab2,
        step_cnab2_measured,
    )
