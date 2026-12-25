#!/usr/bin/env python3
r"""Compile the Triton banded kernels for GPUs that are not at hand.

:mod:`dnsjax.banded_triton` runs on whatever card a job gets, and an AMD
card may never be among them.  Triton compiles for a card by its name
alone, so this compiles both sweeps for each target, on whole and on
trimmed factors, stored for every mode and shared between ``+k`` and ``-k``
(tiles of two spanwise rows), in both precisions, down to what the card
loads (PTX for NVIDIA, a code object for AMD), and prints per kernel:

- the global loads and stores in the loop bodies, and the fused
  multiply-adds, as emitted (Triton may unroll nothing: they are counts
  per row and lane, over the two loops);
- whether anything spills to the stack, which on a kernel bound by
  memory traffic would show in its speed (for NVIDIA as the assembler
  that Triton ships for the card reports it).

It needs Linux and the ``jax-triton`` package, and no GPU::

    uv run python lab/scripts/diagnostics/triton_targets.py
    uv run python lab/scripts/diagnostics/triton_targets.py \
        --targets 90 gfx942 --tiles 2,32 4,32 --warps 4 2

The exit status is 1 if a kernel does not compile or spills.
Compiling says nothing about a kernel's results or speed on the card.
"""

from __future__ import annotations

import argparse
import itertools
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TARGETS = {
    "80": "NVIDIA A100",
    "90": "NVIDIA H100, H200",
    "gfx90a": "AMD Instinct MI200 series",
    "gfx942": "AMD Instinct MI300 series",
}


def compile_kernel(name: str, target: str, dtype: str, warps: int, const):
    """Compile one sweep; return the assembly and its operation counts."""
    import triton.compiler.compiler as compiler
    from triton import compiler as triton_compiler
    from triton._C.libtriton import ir

    from dnsjax import banded_triton

    kernel = getattr(banded_triton, name)
    cuda = target.isdigit()
    gpu = (
        compiler.GPUTarget("cuda", int(target), 32)
        if cuda
        else compiler.GPUTarget("hip", target, 64)
    )
    backend = triton_compiler.make_backend(gpu)
    options = backend.parse_options(
        {"num_warps": warps, "num_stages": 1} | banded_triton.BACKEND_OPTIONS
    )
    pointers = {"L", "U", "L_end", "U_end", "b", "out"}
    signature = {
        p.name: (
            f"*{dtype}"
            if p.name in pointers
            else "constexpr"
            if p.name in const
            else "i32"
        )
        for p in kernel.params
    }
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = compiler.ASTSource(kernel, signature, const, {}).make_ir(
        gpu,
        options,
        backend.get_codegen_implementation(options),
        backend.get_module_map(),
        context,
    )
    meta = {"num_ctas": 1}
    arch = (gpu.arch,) if cuda else ()
    module = backend.make_ttir(module, meta, options, *arch)
    module = backend.make_ttgir(module, meta, options, *arch)
    module = backend.make_llir(module, meta, options, *arch)
    if cuda:
        text = backend.make_ptx(module, meta, options, *arch)
        ops = {
            "loads": r"\bld\.global",
            "stores": r"\bst\.global",
            "fma": r"\bfma\.",
        }
    else:
        text = backend.make_amdgcn(module, meta, options)
        backend.make_hsaco(text, meta, options)
        ops = {
            "loads": r"\b(?:global|flat)_load",
            "stores": r"\b(?:global|flat)_store",
            "fma": r"\bv_fma",
        }
    return text, {k: len(re.findall(v, text)) for k, v in ops.items()}


def spill(text: str, target: str) -> str:
    """What the kernel spills: ``no``, or the bytes or registers."""
    if not target.isdigit():
        found = re.findall(r"\.[sv]gpr_spill_count:\s*(\d+)", text)
        return "no" if not any(map(int, found)) else "+".join(found)
    import triton

    card = re.search(r"\.target\s+(\w+)", text)[1]
    # Triton ships two: the newer one reads the PTX it writes for Hopper.
    name = "ptxas-blackwell" if int(target) >= 90 else "ptxas"
    ptxas = Path(triton.__file__).parent / "backends/nvidia/bin" / name
    with tempfile.TemporaryDirectory() as tmp:
        ptx = Path(tmp, "kernel.ptx")
        ptx.write_text(text)
        out = subprocess.run(
            [ptxas, "-v", f"--gpu-name={card}", ptx]
            + ["-o", Path(tmp, "kernel.cubin")],
            capture_output=True,
            text=True,
        )
    if out.returncode:
        raise RuntimeError(f"{name}: {out.stderr.strip()[:300]}")
    spilled = re.findall(r"(\d+) bytes spill", out.stdout + out.stderr)
    return "no" if not any(map(int, spilled)) else f"{'+'.join(spilled)} B"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compile the Triton banded kernels, card by card."
    )
    ap.add_argument(
        "--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS)
    )
    ap.add_argument("--tiles", nargs="+", default=["2,32"], metavar="KZ,KX")
    ap.add_argument("--warps", nargs="+", type=int, default=[4])
    ap.add_argument("--bandwidths", nargs="+", type=int, default=[8])
    ap.add_argument("--dtypes", nargs="+", default=["fp64", "fp32"])
    a = ap.parse_args()
    failed = 0
    for target, tile, warps, p, dtype, trim, shared, name in itertools.product(
        a.targets,
        a.tiles,
        a.warps,
        a.bandwidths,
        a.dtypes,
        (False, True),
        (False, True),
        ("forward", "transposed"),
    ):
        kz, kx = map(int, tile.split(","))
        if shared and kz != 2:
            continue
        q_l, q_u = (p // 2 + 1, (p + 1) // 2) if trim else (p, p)
        const = {
            "C": 3,
            "F": 3,
            "axis": 1,
            "k": 2,
            "p": p,
            "q_l": q_l,
            "q_u": q_u,
            "n_l": 4 if trim else 0,
            "n_u": 5 if trim else 0,
            "partners": 0o201 if shared else 0,
            "families": 3 if shared else 0,
            "tile_kz": kz,
            "tile_kx": kx,
        }
        label = (
            f"{TARGETS[target]} ({target}) {name} {dtype} p={p} "
            f"tile {kz}x{kx} warps {warps} "
            f"{'trimmed' if trim else 'whole'}{' shared' if shared else ''}"
        )
        try:
            text, ops = compile_kernel(name, target, dtype, warps, const)
            spilled = spill(text, target)
        except Exception as err:  # noqa: BLE001 - reported, and counted
            print(f"FAIL {label}: {type(err).__name__}: {str(err)[:300]}")
            failed += 1
            continue
        ok = spilled == "no"
        failed += not ok
        counts = ", ".join(f"{k} {v}" for k, v in ops.items())
        print(f"{'PASS' if ok else 'FAIL'} {label}: {counts}, spill {spilled}")
    print(f"{failed} failed")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
