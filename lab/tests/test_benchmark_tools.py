r"""The benchmark and diagnostic scripts judge what they measured.

Each case but the last hands the judging part of a script of
``lab/scripts/performance/`` or ``diagnostics/`` a synthetic record of a
run, sound and with each kind of fault, and checks the verdict; no solver
runs and nothing is timed:

1. **``solver_benchmark``**: an energy or a statistic off, not finite or
   missing fails the single-device parity and with it the exit code.
2. **``node_benchmark``**: a sweep whose rows agree, deviate or cannot be
   compared; the layouts ``--np0`` / ``--np1`` keep on either target; a
   ``--workdir`` that holds an earlier sweep, and filters that keep
   nothing, are refused; an arm's own grid sets its padding, and one
   whose flags are refused leaves the other arms their rows.
3. **``memory_budget``**: a layout over the budget reduces ``ny`` to a
   multiple of ``np0``, and keeps it where the caller says so.
4. **``memory_watch``**: a node never seen idle has no base to measure a
   run against.
5. **``grad_probe``**: only a dynamic corrector may refuse reverse mode,
   and a derivative must match its central difference.
6. **``snapshot_holes``**: an archive whose JSON members lie in a hole is
   still scanned, and says which.
7. **``kernel_ab``**: what an arm's name sets, each kernel's fastest
   arm in a table, among those timed on every solve, and how far apart
   round-off can leave two arms' steps.  **``gpu_run``**: the memory line,
   from samples, as ``node_benchmark`` reads it, and that only a run which
   samples makes the kernel launches wait.
   **``banded_solve_profile``**: a pipe pass counts both its ``Hk``
   batches; it imports JAX, hence after the others.
8. **``banded_solve_profile --cpu-smoke``** runs to its end in a process
   per geometry and scheme it splits into stages, whose composition it
   compares with the solver's own pass.

Usage::

    uv run python lab/tests/test_benchmark_tools.py
"""

from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.stdout.reconfigure(line_buffering=True)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(SCRIPTS / "performance"), str(SCRIPTS / "diagnostics")]

import gpu_run  # noqa: E402
import gpu_tables  # noqa: E402
import grad_probe  # noqa: E402
import memory_budget  # noqa: E402
import memory_watch  # noqa: E402
import node_benchmark  # noqa: E402
import snapshot_holes  # noqa: E402
import solver_benchmark  # noqa: E402

NAN = float("nan")
GIB = 2**30


def _said(fn, *args) -> tuple[object, str]:
    """``fn(*args)`` and all that it printed; an exit gives its code."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            value = fn(*args)
        except SystemExit as exc:
            value = exc.code
    return value, out.getvalue()


def _main(module, *argv: str) -> tuple[object, str]:
    with mock.patch.object(sys, "argv", [module.__name__, *argv]):
        return _said(module.main)


def test_solver_benchmark_parity() -> None:
    def child(backend: str) -> dict:
        return {
            "kind": "single",
            "status": "ok",
            "entry": f"pc-{backend}",
            "config": {"backend": backend, "bm0": None, "dt": 0.005},
            "parity": {
                "energy": 0.005,
                "stats": {"D": 0.004, "E": 0.17, "Ub'": 1e-17},
            },
            "step_ms": {
                "icn": 1.0,
                "icn_split": 2.0,
                "icn_unsplit": 1.0,
                "icn_split_correctors": 7,
                "icn_unsplit_correctors": 3,
                "cnab2": 1.0,
            },
            "solve_ms": {},
            "factor_bytes": {"total": GIB},
            "mem": {"peak": {"available": False}},
        }

    def verdict(change) -> tuple[int, str]:
        banded, dense = child("banded"), child("dense")
        change(banded["parity"])
        run = [copy.deepcopy(banded), dense]
        diff = {"status": "PASS", "a": "a", "b": "b", "max_rel_diff": 0.0}
        return _said(
            lambda: solver_benchmark._verdict(
                *solver_benchmark._single_tables(run, 1e-8),
                [diff],
                [],
                run,
                [],
            )
        )

    # A statistic that is round-off in both is not compared with itself.
    code, said = verdict(lambda p: p["stats"].update({"Ub'": 3e-17}))
    assert code == 0 and "PASS pc banded" in said, said
    assert "7/3" in said, said
    for change in (
        lambda p: p.update(energy=0.0075),
        lambda p: p.update(energy=NAN),
        lambda p: p["stats"].update(D=0.0041),
        lambda p: p["stats"].update(D=NAN),
        lambda p: p["stats"].pop("D"),
    ):
        code, said = verdict(change)
        assert code == 1 and "FAIL pc banded" in said, said
    print("solver_benchmark's parity: OK")


def test_node_benchmark() -> None:
    nb = node_benchmark
    t = np.arange(4) * 0.1
    ref = {"t": t, "E": 1.0 + t, "I": 1e-17 * t}

    def sweep(tol, *streams) -> tuple[list[str], bool]:
        rows, reference = [], None
        for stream in streams:
            res = {"status": "ok", "s_per_t": 1.0} | (
                {} if stream is None else {"_stats": stream}
            )
            reference = nb._check_row(res, reference, tol, "row")
            rows.append(nb.Row("row", [], result=res))
        compared = nb._check_reference(rows, tol)
        return [r.result["status"] for r in rows], compared

    off = ref | {"E": ref["E"] + np.array([0, 0, 0, 1e-6])}
    bad = ref | {"E": np.array([1.0, 1.1, NAN, 1.3])}
    late = ref | {"t": t + 7.0}
    assert sweep(1e-8, ref, ref) == (["ok", "ok"], True)
    # A row that deviates was compared, and agrees with nothing.
    assert sweep(1e-8, ref, off) == (["unchecked", "deviates"], True)
    assert sweep(1e-5, ref, off) == (["ok", "ok"], True)
    assert sweep(1e-8, ref, ref, bad)[0] == ["ok", "ok", "deviates"]
    assert sweep(1e-8, ref, late) == (["unchecked", "unchecked"], False)
    assert sweep(1e-8, ref, None) == (["unchecked", "unchecked"], False)
    assert sweep(None, ref) == (["ok"], False)
    assert nb._deviation(bad, ref)[0] == math.inf

    problem = (
        "--phys.system plane-couette --phys.re 330 --res.nx 16 "
        "--res.ny 17 --res.nz 16"
    )
    dry = ("--dry-run", "--solver-args", problem)
    code, said = _main(nb, *dry, "--ranks", "4", "--np0", "2")
    assert code == 0 and said.count("mpirun -np 4") == 1, said
    assert "--map-by core --bind-to core" in said, said
    code, said = _main(nb, *dry, "--ranks", "4", "--mpirun-args", "")
    assert code == 0 and "--bind-to" not in said, said
    code, said = _main(nb, *dry, "--target", "gpu", "--np1", "1")
    assert code == 0 and said.count("--dist.platform cuda") == 1, said
    arm = ("--exe", "a=python gpu_run.py --arm triton:w2", "--np1", "1")
    code, said = _main(nb, *dry, "--target", "gpu", *arm)
    assert "python gpu_run.py --arm triton:w2 --dist.platform" in said, said
    code, said = _main(nb, *dry, "--ranks", "4", "--np0", "3")
    assert code == 2 and "no layout" in said, said
    # Each arm pads its own grid: 15 kz modes on 4 rows, or 35.
    arms = ("--variant", "base=", "--variant", "fine=--res.nz 36")
    code, said = _main(nb, *dry, *arms, "--ranks", "4", "--np0", "4")
    assert "kz 15->16" in said and "kz 35->36" in said, said
    # A flag, and a value, that the solver refuses.
    for bad in ("--not.a.flag 1", "--res.nz 15", "--res.nz many"):
        arms = ("--variant", f"bad={bad}", "--variant", "base=")
        code, said = _main(nb, *dry, *arms, "--ranks", "4", "--np0", "4")
        assert code == 0 and said.count("mpirun -np 4") == 2, (bad, said)
        assert "padding: unknown" in said and "kz 15->16" in said, (bad, said)
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / "row000").mkdir()
        code, said = _main(nb, *dry, "--workdir", scratch)
        assert code == 2 and "earlier sweep" in said, said
    print("node_benchmark: OK")


def test_memory_budget() -> None:
    reduction = memory_budget._reduction
    budget = 2**20
    assert reduction(1, 2, 129, 32, True, budget)[1] == 129
    (lo, hi), ny = reduction(4, 32, 385, 320, True, budget)
    assert (lo, hi) == (64, 128) and ny == 36  # NY_MIN, rounded to np0
    assert reduction(4, 32, 385, 320, False, budget)[1] == 385
    # One tile of kx modes on each device, and two.
    assert reduction(1, 2, 129, 32, True, budget, 32)[0] == (128, 256)
    print("memory_budget: OK")


def test_memory_watch() -> None:
    def samples(first_idle: bool) -> list[str]:
        busy = [not (first_idle and k == 0) for k in range(4)]
        head = "unix,mem_total,mem_available,cgroup_current,cgroup_peak,"
        head += "n_proc,rss_sum,rss_max,pss_sum"
        return [head] + [
            f"{100 + k},{256 * GIB},{(56 if on else 250) * GIB},,,"
            f"{8 * on},{190 * GIB * on},{24 * GIB * on},"
            for k, on in enumerate(busy)
        ]

    for idle, node in ((True, "194.00"), (False, "-")):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            table = root / "memwatch_a.csv"
            table.write_text("\n".join(samples(idle)) + "\n")
            rows = root / "rows.csv"
            rows.write_text("label,status,start_unix,end_unix\nr,ok,101,103\n")
            code, said = _main(
                memory_watch, "summary", scratch, "--rows", str(rows)
            )
        assert code == 0, said
        assert said.splitlines()[-1].split() == ["r", "ok", node, "24.00"]
    print("memory_watch: OK")


def test_grad_probe() -> None:
    walled = ("plane-couette", "iterative-cn", 0, "banded", None)
    fixed = ("plane-couette", "iterative-cn", 3, "banded", None)
    free = ("kolmogorov", "cnab2", 0, None, None)
    good = dict.fromkeys(grad_probe.MODES, "ok")
    good |= {f"{mode}_rel": 1e-9 for mode in grad_probe.MODES}
    loop = "ValueError: ... lax.while_loop ..."
    refused = good | {"grad": loop, "second": loop}
    for row in (walled, fixed, free):
        assert grad_probe.fault(row, good) is None
    assert grad_probe.fault(walled, refused) is None
    for row in (fixed, free):
        assert "reverse" in grad_probe.fault(row, refused)
    for mode, name in grad_probe.MODES.items():
        assert name in grad_probe.fault(walled, refused | {mode: "crash"})
        assert name in grad_probe.fault(fixed, good | {mode: loop})
        for rel in (1e-3, NAN):
            said = grad_probe.fault(fixed, good | {f"{mode}_rel": rel})
            assert name in said and "difference" in said
    row = "plane-couette / iterative-cn"
    for rec, code in ((good, 0), (good | {"batch_rel": 0.5}, 1)):
        with mock.patch.object(grad_probe, "spawn", lambda *a, r=rec: r):
            got, said = _main(grad_probe)
        assert got == code and row in said, said
    cost = {
        f"{k}{u}": 2.0 for k in ("value", "jvp", "grad") for u in ("", "_mib")
    }
    crash = dict.fromkeys(grad_probe.MODES, "crash: x")
    for rec, code in ((cost, 0), (crash, 1)):
        with mock.patch.object(grad_probe, "spawn", lambda *a, r=rec: r):
            got, said = _main(grad_probe, "--cost", "8", "9", "8")
        assert got == code and row in said, said
        assert "dynamic" not in said, said
    # Each kernel once: unset stands for one of the named ones.
    for platform, names in (
        ("cuda", {"none", "triton", "mosaic"}),
        ("cpu", {"none"}),
    ):
        rows = grad_probe.full_rows(platform)
        assert len(set(rows)) == len(rows), platform
        banded = [row for row in rows if row[3] == "banded"]
        assert {row[4] for row in banded} == names, platform
        kept = grad_probe.of_kernels(rows, ["triton", "mosaic"])
        assert kept == tuple(r for r in banded if r[4] != "none"), platform
    code, said = _main(grad_probe, "--kernels", "triton")
    assert code == 2 and "no configuration names" in said, (code, said)
    print("grad_probe: OK")


def test_snapshot_holes() -> None:
    shape = [2, 4, 3, 5]
    zarr = {"shape": shape, "data_type": "complex128"}
    row = 3 * 5 * 16

    def archive(path: Path, broken: str = "") -> None:
        members = {
            snapshot_holes.META_MEMBER: json.dumps({"n_devices": 2}),
            "state/zarr.json": json.dumps(zarr),
            "state/c/0/0/0/0": "x" * (4 * row),
            "state/c/1/0/0/0": "x" * (4 * row),
        }
        with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tf:
            for name, text in members.items():
                data = text.encode()
                if name == broken:
                    data = b"\0" * len(data)
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))

    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "state.tar"
        archive(path)
        found, declared, n_devices, unread = snapshot_holes.chunks(path)
        assert (len(found), declared, n_devices, unread) == (2, 2, 2, [])
        (where,) = snapshot_holes.locate(
            found[1].start + 2 * row, 10, found, n_devices
        )
        assert "component 1, rows 2-2 of 4 (devices 1-1 of 2)" in where
        for broken, n_found, devices in (
            (snapshot_holes.META_MEMBER, 2, None),
            ("state/zarr.json", 0, 2),
        ):
            archive(path, broken)
            found, _, n_devices, unread = snapshot_holes.chunks(path)
            assert (len(found), n_devices) == (n_found, devices)
            assert unread == [broken]
            with (
                mock.patch.object(
                    snapshot_holes, "reports_holes", lambda d: True
                ),
                mock.patch.object(
                    snapshot_holes, "holes", lambda p: [(512, 100)]
                ),
            ):
                code, said = _main(snapshot_holes, str(path), str(path))
            assert code == 1, said
            assert said.count(f"{broken} is not JSON") == 2, said
    print("snapshot_holes: OK")


def test_kernel_scripts() -> None:
    import banded_solve_profile as profile
    import kernel_ab

    arm = kernel_ab.parse_arm("triton:4x64:w8:trimmed")
    assert (arm.tile, arm.warps, arm.trimmed) == ((4, 64), 8, True)
    assert arm.per_lane == 2 and kernel_ab.parse_arm("triton").per_lane == 1
    arm = kernel_ab.parse_arm("triton:trimmed:stencil")
    assert arm.trimmed and arm.stencil
    assert kernel_ab.parse_arm("mosaic:trimmed").trimmed
    arm = kernel_ab.parse_arm("mosaic:barriers")
    assert (arm.tile, arm.barriers, arm.runs) == ((4, 32), True, True)
    arm = kernel_ab.parse_arm("mosaic:shared")
    assert (arm.tile, arm.shared, arm.per_lane) == ((2, 128), True, 4)
    assert kernel_ab.parse_arm("triton:trimmed:shared").tile == (2, 32)
    for name, runs in (
        ("mosaic:shared", True),
        ("triton:2x64:shared", True),
        ("triton:4x32:shared", False),  # more than +k and -k
        ("mosaic:2x64:shared", False),  # a row fills half of its lanes
        ("mosaic:2x32", False),  # half of a warpgroup
        ("mosaic:16x32", False),  # eight numbers a lane
        ("triton:1x16:w4", False),  # half of the lanes idle
        ("triton:1x16:w1", True),
    ):
        assert kernel_ab.parse_arm(name).runs == runs, name
    for name in (
        "cuda",
        "triton:4",
        "mosaic:w2",
        "pallas:w2",
        "pallas:trimmed",
    ):
        try:
            kernel_ab.parse_arm(name)
        except SystemExit:
            continue
        raise AssertionError(f"{name} was taken")
    # Quickest on one solve but wrong on the other, against one that is
    # quicker over both, a slower one, and a step row to ignore.
    rows = (
        ("Lk_op", "half", "ok", 0.1), ("Hk_op", "half", "wrong", ""),
        ("Lk_op", "best", "ok", 0.8), ("Hk_op", "best", "ok", 1.1),
        ("Lk_op", "slow", "ok", 1.0), ("Hk_op", "slow", "ok", 1.0),
        ("Lk_op", "other:x", "ok", 2.0), ("Hk_op", "other:x", "ok", 2.0),
        ("Lk_op", "other:y", "ok", 3.0), ("Hk_op", "other:y", "ok", 1.0),
        ("step", "slow", "ok", 0.1),
    )  # fmt: skip
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "sweep.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, kernel_ab.FIELDS, restval="same")
            writer.writeheader()
            for quantity, name, status, ratio in rows:
                writer.writerow(
                    {"quantity": quantity, "arm": name, "status": status}
                    | {"ratio": ratio}
                )
        # A kernel's own best: here every name but two is a kernel.
        best = kernel_ab.pick(path)
        assert list(best) == ["best", "slow", "other"], best
        assert best["other"] == "other:y", best

    # A step is as right as its solves, but for what an iteration more or
    # less of a corrector that stops at a tolerance changes.
    pinned = kernel_ab.step_limit(1e-11, 1, 1e-5)
    assert 1e-13 <= pinned < 1e-7, pinned
    free = kernel_ab.step_limit(1e-11, 0, 1e-5)
    assert 1e-5 < free < 1e-3, free

    seen: list[str | None] = []
    solver = SimpleNamespace(
        run=None,
        main=lambda _: seen.append(os.environ.get("CUDA_LAUNCH_BLOCKING")),
    )
    for flags in (["--sample-memory"], []):
        with (
            mock.patch.dict(sys.modules, {"dnsjax.__main__": solver}),
            mock.patch.dict(os.environ),
        ):
            os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
            _main(gpu_run, *flags)
    assert seen == ["1", None], seen

    held = iter([[1, 5 * GIB], [2, 9 * GIB], [3, 4 * GIB], None])
    sampler = gpu_run.Sampler(0.1, lambda: next(held))
    sampler.start()
    sampler._thread.join(10)
    sampler.stop()
    said = sampler.summary()
    assert "peak 9.000 GiB, typical 5.000 GiB (3 samples)" in said, said
    record = node_benchmark._parse(said, "", 0)
    assert record["stepping_peak_gib"] == 9, record
    assert record["stepping_typical_gib"] == 5, record

    def times(n_carried: int) -> tuple[float, float]:
        flow = SimpleNamespace(n_carried=n_carried, Lk_op=1, Hk_op=1)
        with mock.patch.object(profile, "bench", lambda *a: 1.0):
            return profile._solve_times(flow, [0], [0])

    assert times(2) == (1.0, 2.0) and times(0) == (1.0, 1.0)
    print("the kernel scripts: OK")


def test_gpu_tables() -> None:
    problem = {"system": "pipe", "n_streamwise": 64, "n_wall": 32}
    problem |= {"n_spanwise": 64, "card": "x"}
    problem |= {"precision": "double", "scheme": "cnab2"}

    def run(
        arm: str, ms: float | None, mesh=(1, 1), purpose="time", nodes=1
    ) -> dict:
        got = {"status": "too big"}
        if ms is not None:
            got = {"status": "ok", "s_per_step": ms / 1e3, "s_per_rhs": 1.0}
            got |= {"peak_gib": 3.0, "stepping_typical_gib": 2.0}
        np0, np1 = mesh
        got |= {"arm": arm, "purpose": purpose, "np0": np0, "np1": np1}
        got |= {"nodes": nodes}
        return dict.fromkeys(gpu_tables.COLUMNS, "") | problem | got

    rows = [run("a", 10), run("a", 10.2), run("b", 5), run("b", 6)]
    rows += [run("a", 99, purpose="memory"), run("c", None)]
    rows += [run("a", 4, (2, 2)), run("d", 7) | {"status": "FAILED"}]
    rows += [run("a", 8, (2, 1)), run("a", 9, (2, 1), nodes=2)]
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "records.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, gpu_tables.COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        code, said = _main(gpu_tables, str(path), "--reference", "b")
        assert code == 0, said
        path.write_text(path.read_text().replace("s_per_rhs", "other", 1))
        code, refused = _main(gpu_tables, str(path))
        assert "no column ['s_per_rhs']" in str(code) + refused, refused
    lines = said.splitlines()
    # Every run is in the mean but the one that sampled; a wide point says so.
    assert any("| a | 10.1 | 10–10.2 (2) |" in x for x in lines), said
    assert any("1.836 |" in x for x in lines if "| a |" in x), said
    assert any("| b | 5.5\\* |" in x for x in lines), said
    assert any(x.endswith("b: 5, 6 ms") for x in lines), said
    assert any("| c | too big |" in x for x in lines), said
    assert not any("| d |" in x for x in lines), said
    # Four GPUs against the mean of one: 10.1 / 4, over 4.
    assert any(x.endswith("| 4 | 2.52 | 0.63 |") for x in lines), said
    # Two GPUs of one node are not two nodes with one each.
    for mesh, ms, up in (("2 x 1", 8, 1.26), ("2 x 1 on 2 nodes", 9, 1.12)):
        want = f"| 2 | {mesh} | {ms} | {up} | {up / 2:.2f} |"
        assert any(x.endswith(want) for x in lines), (want, said)
    # A peak while stepping needs a run that sampled; the run's own does not.
    held = said[said.index("Memory, x:") : said.index("Memory, x, 2 x 1")]
    assert "| a | 3.0 | - | 2.0 |" in held, held
    assert "| b | 3.0 | - | - |" in held, held
    assert held.count("| a |") == 1 and "| c | too big |" in held, held
    # A table's rows have the cells of its head.
    for i, x in enumerate(lines):
        if x.startswith("|---"):
            body = [y for y in lines[i + 1 :]]
            body = body[: body.index("")]
            assert {y.count("|") for y in body} == {lines[i - 1].count("|")}
    print("gpu_tables: OK")


def test_profile_stages() -> None:
    script = SCRIPTS / "performance" / "banded_solve_profile.py"

    def run(flags: str) -> tuple[str, int, str]:
        cmd = [sys.executable, str(script), "--cpu-smoke", *flags.split()]
        env = {**os.environ, "NPROC": "2"}
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        return flags, r.returncode, r.stdout + r.stderr

    rows = [
        "--system plane-couette",
        "--system plane-couette --legacy-imm",
        "--system pipe",
        "--system taylor-couette",
    ]
    with ThreadPoolExecutor(2) as pool:
        for flags, code, said in pool.map(run, rows):
            assert code == 0, f"{flags}: {said[-600:]}"
            assert "stage split: _imm_iteration's result to" in said, flags
    print("the solve profile's stages: OK")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for case in tests:
        case()
        print(f"  PASS  {case.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
