r"""The banded solve's GPU kernels, without a GPU.

What runs is each kernel's own source, on the CPU (``_gpu_kernels.py``), in
double precision unless a row says otherwise.  Every reference is a dense
solve in NumPy, so none shares code with what it checks.  With
`$x = A^{-1} b$`, and `$A$` and `$b$` moving along straight lines at the
rates `$A'$` and `$b'$`,

.. math::

    x' = A^{-1}(b' - A' x), \qquad x'' = -2 A^{-1} A' x'.

``sweep``
    The kernel alone against the dense solve, both ways (`$A$` and `$A^T$`):
    half-bandwidths 1, 3 and 8, one and two columns, one operator, one per
    right-hand side and one per several, either component axis, whole and
    trimmed factors, `$U$` without wide rows (the pipe's) among them, and
    shared ones; in single precision too, the type of the result asserted.
``solve``
    :meth:`~dnsjax.solvers.PerModeBandedOperator.solve` on a mode
    plane that no tile divides, a system of its own in every mode, real and
    complex.
``derivatives``
    Forward mode, reverse mode and a second derivative (forward over
    reverse), with respect to the operator and the right-hand side at once,
    through the factorization and the kernel's storage.
``batches``
    ``jax.vmap`` over right-hand sides, over operators and over both, and
    over directions of a derivative.
``lowering``
    The solve lowers for ``cuda`` as one kernel call and its derivative in
    forward mode as two, a batch adding none.  Where Triton is installed
    (Linux, ``jax-triton``) its compiler runs, for the H100 and the A100.
    ``shard_map``'s transpose compares the shardings of cotangents, which
    under an abstract mesh do not compare equal, so reverse mode is
    lowered on a GPU only (``lab/scripts/diagnostics/grad_probe.py``).

``solve``, ``derivatives``, ``batches`` and ``lowering`` run on whole
factors and on trimmed ones (:data:`TRIM`), from bands whose interior rows
reach half as far as the end ones, as a finite-difference operator's do.
Where a device holds every spanwise mode, they run again on factors stored
for ``k >= 0`` alone, from bands of which one family is its own mirror image
and two are each other's (:data:`PARTNERS`).  ``images`` checks that the
build finds that map, and refuses to share where one entry differs.

All but ``sweep`` and ``images`` run on one device and on a ``(1, 2)`` and a
``(2, 2)`` mesh, a process each.  What a CPU cannot show is that the
compiled program is right on a card.  ``--dist.platform cuda`` runs the
compiled kernels, all but ``lowering``, and ``--meshes 1x1`` leaves out what
takes several GPUs.

Usage::

    uv run python tests/test_banded_kernels.py [--only solve ...]
    uv run python tests/test_banded_kernels.py --dist.platform cuda \
        --meshes 1x1
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from _live import report

CHECKS = ("sweep", "images", "solve", "derivatives", "batches", "lowering")
N, P = 14, 4

#: The trimmed factors, as ``dnsjax.solvers._BandTrim``'s fields, of a band
#: whose rows reach :data:`REACH` from the diagonal but for its ``WIDE``
#: first and last.  Elimination carries the reach of the last wide row at
#: the top one row further, so the upper factor keeps a full row more.
REACH, WIDE = 2, 3
TRIM = (REACH, WIDE, REACH, WIDE + 1)

#: The checks that choose their factors themselves, on one device.
ALONE = ("sweep", "images")

#: The mirrored families, by the number of them.
PARTNERS = {1: (0,), 3: (1, 0, 2)}


def _dense_from_factors(L, U):
    """`$LU$` from factors stored for a kernel: ``(F, Nkz, Nkx, N, N)``."""
    import numpy as np

    F, n, p, nkz, nkx = L.shape
    lower = np.zeros((F, nkz, nkx, n, n)) + np.eye(n)
    upper = np.zeros_like(lower)
    for i in range(n):
        upper[..., i, i] = 1 / U[:, i, 0]
        for d in range(p):
            if i - p + d >= 0:
                lower[..., i, i - p + d] = L[:, i, d]
            if i + 1 + d < n:
                upper[..., i, i + 1 + d] = U[:, i, d + 1]
    return lower @ upper


def _dense_solve(A, b):
    """NumPy's solve of ``(..., z, x, N, N)`` with ``(..., N, z, x)``."""
    import numpy as np

    moved = np.moveaxis(b, -3, -1)[..., None]
    return np.moveaxis(np.linalg.solve(A, moved)[..., 0], -1, -3)


def _close(got, want, label: str, tol: float = 1e-12) -> None:
    import numpy as np

    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, (label, got.shape, want.shape)
    error = np.abs(got - want).max() / np.abs(want).max()
    assert error < tol, f"{label}: relative error {error:.1e}"


def check_sweep(kernel: str) -> None:
    import _gpu_kernels
    import jax.numpy as jnp
    import numpy as np

    import dnsjax.solvers as solvers
    from dnsjax.parameters import kernel_tile

    rng = np.random.default_rng(1)
    tile = kernel_tile(kernel)
    n, rows_kz = 21, 3  # of the shared factors
    rows = 0
    for p, k, (C, F), trim, partners in (
        (1, 2, (1, 1), None, None),
        (3, 1, (3, 3), None, None),
        (3, 2, (3, 1), None, None),
        (8, 2, (3, 3), None, None),
        (8, 2, (6, 3), None, None),
        (8, 2, (3, 3), solvers._BandTrim(5, 4, 4, 5), None),
        (3, 2, (4, 2), solvers._BandTrim(1, 3, 2, 2), None),
        (8, 2, (2, 2), solvers._BandTrim(5, 4, 4, 0), None),
        (3, 1, (3, 1), None, (0,)),
        (8, 2, (6, 3), None, (1, 0, 2)),
        (3, 2, (4, 4), solvers._BandTrim(1, 3, 2, 2), (1, 0)),
    ):
        mirror = partners and solvers._Mirror(partners)
        if mirror:
            z = 2 * rows_kz
            with _gpu_kernels.executing(kernel):
                x = solvers._kernel_tile(True)[1]
        else:
            z, x = 2 * tile[0], tile[1]
        # Trimmed, the interior rows reach less far than the end ones.
        L = 0.2 * rng.normal(size=(F, n, p, z, x))
        U = 0.2 * rng.normal(size=(F, n, p + 1, z, x))
        U[:, :, 0] = 0.7 + 0.1 * rng.random((F, n, z, x))
        whole = trim is None
        if not whole:
            L[:, : n - trim.lower_rows, : p - trim.lower] = 0
            U[:, trim.upper_rows :, trim.upper + 1 :] = 0
        if mirror:  # the rows of family f from the end: its partner's
            of = np.arange(F)
            of += np.array(partners)[of % len(partners)] - of % len(partners)
            for a in (L, U):
                a[..., rows_kz:, :] = a[of][..., rows_kz - 1 :: -1, :]
        A = _dense_from_factors(L, U)[np.arange(C) % F]
        b = rng.normal(size=(C, n, k, z, x))
        for dtype, tol in ((np.float64, 1e-13), (np.float32, 1e-5)):
            factors = (L, U)
            if not whole:
                cut = [
                    solvers._trim_factors(*pair, trim)
                    for pair in zip(L, U, strict=True)
                ]
                factors = tuple(map(np.stack, zip(*cut, strict=True)))
            if mirror:
                factors = tuple(f[..., :rows_kz, :] for f in factors)
            factors = tuple(jnp.asarray(f, dtype) for f in factors)
            for transpose in (False, True):
                At = A.swapaxes(-1, -2) if transpose else A
                want = np.stack(
                    [_dense_solve(At, b[:, :, c]) for c in range(k)], axis=2
                )
                for axis in (0, 1):
                    rhs = jnp.asarray(np.moveaxis(b, 0, axis), dtype)
                    with _gpu_kernels.executing(kernel):
                        got = solvers._sweep(
                            factors, rhs, axis, transpose, mirror
                        )
                    assert got.dtype == dtype, got.dtype
                    label = (
                        f"p={p} k={k} C={C} F={F} trim={trim} "
                        f"partners={partners} axis={axis} "
                        f"transpose={transpose} {dtype.__name__}"
                    )
                    _close(np.moveaxis(got, axis, 0), want, label, tol)
                    rows += 1
    print(f"sweep: {rows} solves match the dense ones")


class _Case:
    """Operators over the mode plane, a band and a dense matrix each.

    Every mode and component has a system of its own, so that a mode or a
    component solved with another's factors fails.  With *trimmed*, the
    bands and the operator's storage are those of :data:`TRIM`; *shared*,
    the modes ``-k`` repeat the ``+k`` of :data:`PARTNERS`, and the
    operator stores ``k >= 0`` alone.
    """

    def __init__(self, families: int, seed: int, trimmed: bool, shared: bool):
        import jax
        import numpy as np
        from jax.sharding import NamedSharding, PartitionSpec

        from dnsjax.sharding import sharding

        self.rng = np.random.default_rng(seed)
        self.families = families
        self.trimmed, self.shared = trimmed, shared
        # No tile divides a device's plane, on any mesh.
        self.plane = (5 if shared else 3 * sharding.np0, 5 * sharding.np1)

        def place(a, *spec):
            on = NamedSharding(sharding.mesh, PartitionSpec(*spec))
            return jax.device_put(np.asarray(a), on)

        self.place_band = lambda a: place(a, sharding.a0, sharding.a1)
        self.place_field = lambda a: place(
            a, *(None,) * (a.ndim - 2), sharding.a0, sharding.a1
        )

    def bands(self, scale: float, diagonal: float):
        """One random band per family, as placed arrays and dense."""
        import numpy as np

        i, j = np.indices((N, N))
        inside = np.abs(i - j) <= P
        if self.trimmed:
            inside &= (
                (np.abs(i - j) <= REACH)
                | ((i < WIDE) & (j > i))
                | ((i >= N - WIDE) & (j < i))
            )
        dense = np.where(
            inside,
            scale * self.rng.normal(size=(self.families, *self.plane, N, N)),
            0.0,
        ) + diagonal * np.eye(N)
        if self.shared:
            behind = dense[list(PARTNERS[self.families])]
            dense[:, 3:] = behind[:, 2:0:-1]
        band = np.zeros((*dense.shape[:-1], 2 * P + 1))
        for d in range(2 * P + 1):
            at = np.arange(max(0, P - d), min(N, N + P - d))
            band[..., at, d] = dense[..., at, at - P + d]
        return [self.place_band(b) for b in band], dense

    def field(self, *lead: int, dtype=complex):
        import numpy as np

        shape = (*lead, *self.plane)
        b = self.rng.normal(size=shape)
        if dtype is complex:
            b = b + 1j * self.rng.normal(size=shape)
        return self.place_field(b), np.asarray(b)

    def operator(self, bands):
        """The operator the solver stores for *bands*, differentiable."""
        import dnsjax.solvers as solvers

        factors = [solvers._banded_factor_mode_inner(a) for a in bands]
        trim = solvers._BandTrim(*TRIM) if self.trimmed else None
        mirror = None
        if self.shared:
            mirror = solvers._Mirror(PARTNERS[self.families])
        return solvers._pack_banded_factors(factors, trim, mirror)


#: Families, and the right-hand side's leading axes with its component axis.
SHAPES = ((1, (N,), 0), (1, (3, N), 0), (1, (N, 3), 1)) + (
    (3, (3, N), 0),
    (3, (N, 3), 1),
)


def check_images(kernel: str) -> None:
    """The build shares what it may, and one odd entry stops it."""
    import _gpu_kernels
    import jax
    import jax.numpy as jnp
    import numpy as np

    import dnsjax.solvers as solvers

    solvers._SHARE_KERNEL_FACTORS = True
    with _gpu_kernels.executing(kernel):
        for families, want in PARTNERS.items():
            case = _Case(families, 40, trimmed=True, shared=True)
            bands, A = case.bands(0.3, 3.0)
            b, b_np = case.field(families, N)
            op = solvers._build_banded_operator(bands, "shared")
            assert op.mirror == solvers._Mirror(want), op.mirror
            assert op.L.shape[-2] == 3, op.L.shape
            whole = op.solve(b)
            _close(whole, _dense_solve(A, b_np), f"{families} shared")
            # The rebuild of an adaptive run keeps the storage.
            bands_dt, A_dt = case.bands(0.5, 2.5)
            again = jax.jit(solvers._factor_banded_operator)(bands_dt, op)
            assert jax.tree.structure(again) == jax.tree.structure(op)
            _close(again.solve(b), _dense_solve(A_dt, b_np), "rebuilt")
            # A mode of -k that differs by one rounding.
            bands[-1] = bands[-1].at[4, 0, N // 2, P].multiply(1 + 2**-52)
            odd = solvers._build_banded_operator(bands, "odd")
            assert odd.mirror is None and odd.L.shape[-2] > 3, odd.L.shape
            _close(odd.solve(b), np.asarray(whole), f"{families} odd")
        # Two families alike at every k but not mirrored: nothing to share.
        uneven = _Case(1, 41, trimmed=False, shared=False)
        bands = uneven.bands(0.3, 3.0)[0] * 2
        op = solvers._build_banded_operator(
            [jnp.concatenate([a, a[:2]]) for a in bands], "uneven"
        )
        assert op.mirror is None, op.mirror
    print("images: found where they are, refused where one entry differs")


def check_solve(kernel: str, **storage: bool) -> None:
    import _gpu_kernels
    import jax
    import numpy as np

    for families, lead, axis in SHAPES:
        case = _Case(families, families, **storage)
        bands, A = case.bands(0.3, 3.0)
        for dtype in (float, complex):
            b, b_np = case.field(*lead, dtype=dtype)
            with _gpu_kernels.executing(kernel):
                x = jax.jit(
                    lambda bands, b, axis=axis, case=case: case.operator(
                        bands
                    ).solve(b, component_axis=axis)
                )(bands, b)
            assert x.dtype == b_np.dtype, x.dtype
            assert x.sharding.spec == b.sharding.spec, x.sharding
            stacked = np.moveaxis(b_np, axis, 0) if len(lead) == 2 else b_np
            want = _dense_solve(A if len(lead) == 2 else A[0], stacked)
            if len(lead) == 2:
                want = np.moveaxis(want, 0, axis)
            _close(x, want, f"{families} operator(s), {lead}, {dtype}")
    print(f"solve: {2 * len(SHAPES)} operators match the dense ones")


def check_derivatives(kernel: str, **storage: bool) -> None:
    import _gpu_kernels
    import jax
    import jax.numpy as jnp
    import numpy as np

    for families, lead, axis in SHAPES[2:4]:
        case = _Case(families, 10 + families, **storage)
        bands, A = case.bands(0.3, 3.0)
        dbands, dA = case.bands(0.2, 0.5)
        (b, b_np), (db, db_np) = case.field(*lead), case.field(*lead)

        def first(a, axis=axis):
            return np.moveaxis(a, axis, 0)

        x = _dense_solve(A, first(b_np))
        applied = np.einsum("...zxij,...jzx->...izx", dA, x)
        dx = _dense_solve(A, first(db_np) - applied)
        ddx = _dense_solve(A, -2 * np.einsum("...zxij,...jzx->...izx", dA, dx))
        # E = |x|^2 / 2 along the line, and its two derivatives.
        slope = np.sum((x.conj() * dx).real)
        curvature = np.sum(np.abs(dx) ** 2 + (x.conj() * ddx).real)

        def solve(bands, b, axis=axis, case=case):
            return case.operator(bands).solve(b, component_axis=axis)

        def energy(bands, b, solve=solve):
            return jnp.sum(jnp.abs(solve(bands, b)) ** 2) / 2

        def along(gradient, direction):
            # JAX's gradient of a real function: df = Re(sum(g * dz)).
            pairs = zip(
                jax.tree.leaves(gradient),
                jax.tree.leaves(direction),
                strict=True,
            )
            return sum(jnp.sum(g * d).real for g, d in pairs)

        at, to = (bands, b), (dbands, db)
        gradient = jax.grad(energy, argnums=(0, 1))
        with _gpu_kernels.executing(kernel):
            forward = jax.jit(lambda at, to, f=solve: jax.jvp(f, at, to))
            got_x, got_dx = forward(at, to)
            reverse = jax.jit(lambda at, to, g=gradient: along(g(*at), to))
            got_slope = float(reverse(at, to))
            got_curvature = float(
                jax.jit(
                    lambda at, to, f=reverse: jax.jvp(
                        lambda *at: f(at, to), at, to
                    )[1]
                )(at, to)
            )
        label = f"{families} operator(s), component axis {axis}"
        _close(first(np.asarray(got_x)), x, f"{label}: value")
        _close(first(np.asarray(got_dx)), dx, f"{label}: forward mode")
        for what, got, want in (
            ("reverse mode", got_slope, slope),
            ("second derivative", got_curvature, curvature),
        ):
            error = abs(got / want - 1)
            assert error < 1e-11, f"{label}: {what} off by {error:.1e}"
    print("derivatives: forward, reverse and second match the dense ones")


def check_batches(kernel: str, **storage: bool) -> None:
    import _gpu_kernels
    import jax
    import jax.numpy as jnp
    import numpy as np

    size = 2
    for families, lead, axis in SHAPES[1:4]:
        case = _Case(families, 20 + families, **storage)
        made = [case.bands(0.3, 3.0) for _ in range(size)]
        fields = [case.field(*lead) for _ in range(size)]

        def solve(bands, b, axis=axis, case=case):
            return case.operator(bands).solve(b, component_axis=axis)

        def want(i, j, made=made, fields=fields, axis=axis):
            b = np.moveaxis(fields[j][1], axis, 0)
            return np.moveaxis(_dense_solve(made[i][1], b), 0, axis)

        bands = jax.tree.map(lambda *a: jnp.stack(a), *[m[0] for m in made])
        b = jnp.stack([f[0] for f in fields])
        for over, args, axes, pairs in (
            ("right-hand sides", (made[0][0], b), (None, 0), ((0, 0), (0, 1))),
            ("operators", (bands, fields[0][0]), (0, None), ((0, 0), (1, 0))),
            ("both", (bands, b), (0, 0), ((0, 0), (1, 1))),
        ):
            with _gpu_kernels.executing(kernel):
                got = jax.jit(jax.vmap(solve, in_axes=axes))(*args)
            _close(
                got,
                np.stack([want(i, j) for i, j in pairs]),
                f"{families} operator(s), axis {axis}, over {over}",
            )

        # The solve is linear in b: its derivative along b' solves for b'.
        with _gpu_kernels.executing(kernel):
            got = jax.jit(
                jax.vmap(
                    lambda d, at=(made[0][0], b[0]), f=solve: jax.jvp(
                        lambda rhs: f(at[0], rhs), (at[1],), (d,)
                    )[1]
                )
            )(b)
        _close(
            got,
            np.stack([want(0, j) for j in range(size)]),
            f"{families} operator(s), axis {axis}, over directions",
        )
    print("batches: every one matches the dense solves")


def check_lowering(kernel: str, **storage: bool) -> None:
    import _gpu_kernels
    import _triton_on_numpy
    import jax
    from jax.sharding import NamedSharding

    from dnsjax.sharding import sharding

    target = _gpu_kernels.KERNELS[kernel]
    host = sharding.mesh
    gpus = _gpu_kernels.abstract_gpu_mesh(
        (sharding.np0, sharding.np1), host.axis_names
    )

    def abstract(leaf):
        on = NamedSharding(gpus, leaf.sharding.spec)
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=on)

    compiled = kernel == "triton" and _triton_on_numpy.real_lowering()
    for families, lead, axis in SHAPES[2:4]:
        case = _Case(families, 30, **storage)
        b = case.field(*lead)[0]
        with _gpu_kernels.executing(kernel):
            op = case.operator(case.bands(0.3, 3.0)[0])

        def solve(op, b, axis=axis):
            return op.solve(b, component_axis=axis)

        for name, f, calls in (
            ("solve", solve, 1),
            ("forward mode", lambda *at, f=solve: jax.jvp(f, at, at), 2),
            ("batch", lambda op, b, f=solve: jax.vmap(
                lambda s: f(op, s * b))(jax.numpy.arange(1.0, 4.0)), 1),
        ):  # fmt: skip
            for capability in (90, 80) if compiled else (90,):
                args = jax.tree.map(abstract, (op, b))
                sharding.mesh = gpus
                try:
                    with (
                        _gpu_kernels.lowering(kernel, capability),
                        jax.sharding.use_abstract_mesh(gpus),
                    ):
                        text = (
                            jax.jit(lambda *at, f=f: f(*at))
                            .trace(*args)
                            .lower(lowering_platforms=("cuda",))
                            .as_text()
                        )
                finally:
                    sharding.mesh = host
                found = text.count(f"@{target}")
                label = f"{families} operator(s), {name}, sm_{capability}"
                assert found == calls, f"{label}: {found} kernels, not {calls}"
    how = "compiled by Triton" if compiled else "lowered"
    print(f"lowering: {how}; one kernel call a solve, two in forward mode")


def _worker(check: str, kernel: str, np0: int, np1: int) -> None:
    from dnsjax.bootstrap import configure_jax_platform, platform_from_argv
    from dnsjax.parameters import (
        Parameters,
        padded_res,
        params,
        update_parameters,
    )

    update_parameters(
        Parameters(
            dist={"np0": np0, "np1": np1}, res={"nx": 8, "ny": N, "nz": 8}
        )
    )
    padded_res.set_padded_resolution(params)
    configure_jax_platform(platform_from_argv(), double_precision=True)
    run = globals()[f"check_{check}"]
    if check in ALONE:
        run(kernel)
        return
    # Shared factors need a device with every spanwise mode, and the other
    # meshes show nothing new of the rest.
    kinds = {(1, 1): (False, True), (1, 2): (True,)}
    for shared in kinds.get((np0, np1), (False,)):
        for trimmed in (False, True):
            print("shared" if shared else "", "trimmed" * trimmed, end=" ")
            run(kernel, trimmed=trimmed, shared=shared)


def _main(
    only: list[str],
    kernels: list[str],
    meshes: list[tuple[int, int]],
    platform: str,
    jobs: int,
) -> None:
    rows = [
        (check, kernel, mesh)
        for kernel in kernels
        for check in only
        for mesh in meshes
        if check not in ALONE or mesh == (1, 1)
    ]

    def run(row) -> tuple[str, str]:
        check, kernel, (np0, np1) = row
        label = f"{check} {kernel} ({np0}, {np1})"
        flag = f"--xla_force_host_platform_device_count={np0 * np1}"
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker"]
            + [check, kernel, str(np0), str(np1), "--dist.platform", platform],
            capture_output=True,
            text=True,
            env={**os.environ, "DNSJAX_QUIET_STARTUP": "1", "XLA_FLAGS": flag},
            timeout=900,
        )
        if proc.returncode:
            why = (proc.stderr or proc.stdout).strip()[-1500:]
            print(f"FAIL {label}: {why}", flush=True)
            return label, why
        print(f"PASS {label}: {proc.stdout.strip().splitlines()[-1]}")
        return label, ""

    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(run, rows))
    failures = [r for r in results if r[1]]
    sys.exit(report(len(results) - len(failures), failures))


def main() -> None:
    from _gpu_kernels import KERNELS

    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="The GPU kernels on the CPU.")
    ap.add_argument(
        "--worker", nargs=4, metavar=("CHECK", "KERNEL", "NP0", "NP1")
    )
    ap.add_argument("--only", nargs="+", choices=CHECKS, default=list(CHECKS))
    ap.add_argument(
        "--kernels", nargs="+", choices=list(KERNELS), default=list(KERNELS)
    )
    ap.add_argument("--jobs", type=int, default=4, help="processes at once")
    ap.add_argument("--meshes", nargs="+", default=["1x1", "1x2", "2x2"])
    ap.add_argument("--dist.platform", dest="platform", default="cpu")
    args = ap.parse_args()
    if args.worker:
        check, kernel, np0, np1 = args.worker
        _worker(check, kernel, int(np0), int(np1))
    else:
        meshes = [tuple(map(int, mesh.split("x"))) for mesh in args.meshes]
        # A card holds one process, whose kernels are compiled for good.
        gpu = args.platform != "cpu"
        only = [c for c in args.only if not (gpu and c == "lowering")]
        jobs = 1 if gpu else args.jobs
        _main(only, args.kernels, meshes, args.platform, jobs)


if __name__ == "__main__":
    main()
