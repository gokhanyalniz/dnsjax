r"""Cluster diagnostic: is the snapshot GDS path live, and is it starved?

Two questions, both needing real hardware and a real filesystem:

**Engagement -- is the GDS path even taken?**  Part A replicates the
check of :func:`dnsjax.snapshot._gds_available` (its docstring lists
the four conditions) step by step and goes further: it diffs the
``nvidia-fs`` kernel counters across a real transfer, the only way to
tell an engaged GDS path from a silent POSIX fallback.

**Starvation -- what limits the snapshot's transfer rate?**  Not queue
depth (one *blocking* ``CuFile`` call per span, ~1e5 of them per device
in the solver layout): measured on BeeGFS, ``pwrite`` futures are within
4 % of blocking on writes at every span size and *worse* on reads.  What
costs is **transfer size** -- one contiguous call moves the same 97.7 MiB
30-90x faster than 200 k spans do, and strided small *writes* are
punished hardest (512 B at stride 4 is 90x the stride-1 write, while the
same reads are only 3x worse).  That measurement is why ``snapshot.py``
reshards onto an I/O layout that cuts the file's *slowest* axis before
writing, so a device's bytes are one contiguous range per component.
Part C reports the resulting span census next to the timings; Part B
prices the span pattern itself, engine by engine, and is the evidence
for both conclusions.

Part A  environment + the engagement verdict (kvikIO, cupy,
        nvidia-fs counters, the target filesystem, ``KVIKIO_*``).
Part B  the span-pattern benchmark: the solver layout's ownership
        pattern, which the I/O layout replaces (``nspans`` spans of
        ``span_bytes``, every ``stride``-th block -- ``stride`` is
        ``np1``), written and read by each engine.  Engines:
        ``blocking`` (one call at a time, as the writer makes them),
        ``pwrite:D`` (queued pwrite at queue depth D), ``contig`` (one
        whole-buffer call -- the bandwidth ceiling this layout cannot
        reach), ``host`` (device->host copy per span + POSIX pwrite: the
        no-GDS host fallback's staging), ``buffered`` (the host
        fallback's buffered ``seek`` + ``write``, from a host buffer) and
        ``posix`` (POSIX from an already-host buffer -- the storage-only
        reference).  Every read is verified against the
        written pattern.  A wrong one, or a transfer that raises, here
        or in Part C, ends the run with status 1.
Part C  ``--end-to-end``: the real ``save_snapshot`` /
        ``load_snapshot`` at a real resolution and mesh, plus the slab
        census of the I/O layout and the write engine timed on its own
        (so the save splits into "layout work" and "bytes to disk").
        Run it on both one-dimensional grids -- ``--np1 4`` and
        ``--np0 4`` -- and on ``--np0 2 --np1 2``: the same state
        through all three is the check that the mesh does not decide
        the cost.  Only the reshard should differ (one exchange or
        two); the slab census is the same on every grid.
        ``--end-to-end-only`` runs Part C alone: Part B's span sweep
        is the expensive part and does not change between meshes.

Run on a GPU node, from a directory on the **scratch / parallel
filesystem** the runs write to (``--outdir``)::

    .venv/bin/python lab/scripts/diagnostics/gds_probe.py \
        --outdir /path/to/scratch/gdsprobe

    # add the real snapshot path (single process, all visible GPUs)
    .venv/bin/python lab/scripts/diagnostics/gds_probe.py \
        --outdir /path/to/scratch/gdsprobe --end-to-end \
        --dist.platform cuda --np0 4 --ny 193 --nx 256 --nz 256

Part A alone is cheap and needs no GPU allocation beyond a node with
the driver::

    .venv/bin/python lab/scripts/diagnostics/gds_probe.py --env-only

``--cpu-smoke`` runs Part B's POSIX engines and Part C on CPU at a tiny
resolution (all but the reshard comparison, which needs two devices),
so the harness can be validated on a machine with no GPU, no cupy and
no kvikIO.  Save the full stdout (e.g. ``| tee run.log``); it is the
report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

MIB = 1 << 20
GIB = 1 << 30

#: The random IC's seed for Part C's snapshot.  Fixed on purpose, like
#: every seed in the benchmarks and diagnostics (``init.random_seed``
#: itself defaults to drawing one).
IC_SEED = 1

# Span sizes that bracket the range the *solver* layout would write
# (Part B is a synthetic study of that layout, not of what ships):
# 512 B is the docstring's worst case (np1 = 4 at nx = 256), 1 MiB is
# a np1 = 1 mesh.  The shipped I/O layout writes tens of MiB.
DEFAULT_SPANS = "512,4096,65536,1048576"
DEFAULT_DEPTHS = "4,16,64,256"

NVFS_STATS = Path("/proc/driver/nvidia-fs/stats")
NVFS_VERSION = Path("/proc/driver/nvidia-fs/version")


# ── Part A: environment and the engagement verdict ───────────────────


def _read_proc(path: Path, limit: int = 40) -> list[str]:
    try:
        return path.read_text().splitlines()[:limit]
    except OSError:
        return []


def _nvfs_counters() -> dict[str, int]:
    """Parse the integer counters of ``/proc/driver/nvidia-fs/stats``."""
    out: dict[str, int] = {}
    for line in _read_proc(NVFS_STATS, limit=200):
        parts = line.replace("=", " ").split()
        key = parts[0] if parts else ""
        for tok in parts[1:]:
            if tok.isdigit():
                out[f"{key}:{len(out)}"] = int(tok)
    return out


def _mount_of(path: Path) -> tuple[str, str, str]:
    """``(device, fstype, options)`` of the mount *path* lives on."""
    best = ("?", "?", "?")
    best_len = -1
    target = str(path.resolve())
    try:
        lines = Path("/proc/mounts").read_text().splitlines()
    except OSError:
        return best
    for line in lines:
        f = line.split()
        if len(f) < 4:
            continue
        mnt = f[1]
        if (target == mnt or target.startswith(mnt.rstrip("/") + "/")) and (
            len(mnt) > best_len
        ):
            best_len = len(mnt)
            best = (f[0], f[2], f[3])
    return best


def _defaults_dump(kvikio) -> None:
    """Print every readable ``kvikio.defaults`` property."""
    d = kvikio.defaults
    names = sorted(n for n in dir(d) if not n.startswith("_"))
    for n in names:
        try:
            val = getattr(d, n)
            if callable(val):
                val = val()
        except Exception as exc:
            val = f"<{type(exc).__name__}: {exc}>"
        print(f"    defaults.{n:28} {val!r}")


def _part_a(outdir: Path) -> dict:
    """Environment report; returns what Part B needs to know."""
    import platform
    import sys

    print("=" * 72)
    print("PART A -- environment and the engagement verdict")
    print("=" * 72)
    print(f"  host      {platform.node()}")
    print(f"  python    {sys.version.split()[0]}")
    dev, fstype, opts = _mount_of(outdir)
    print(f"  outdir    {outdir}")
    print(f"    mount   {dev}  type={fstype}")
    print(f"    options {opts}")
    print(
        "  (GDS needs a supported filesystem -- ext4/xfs with "
        "nvidia-fs,\n   Lustre, GPFS, WekaFS, BeeGFS.  Anything else "
        "falls back to\n   the compat path, which is POSIX with extra "
        "steps.)"
    )
    for var in sorted(os.environ):
        if var.startswith("KVIKIO") or var.startswith("CUFILE"):
            print(f"  env       {var}={os.environ[var]}")

    ver = _read_proc(NVFS_VERSION, limit=5)
    print(f"  nvidia-fs {'; '.join(ver) if ver else 'NOT LOADED'}")
    print(f"  nvidia-fs stats readable: {NVFS_STATS.exists()}")

    have = {"kvikio": False, "cupy": False}
    # Read *before* anything imports the submodule: ``import a.b``
    # binds ``b`` as an attribute of ``a``, so asked afterwards this
    # could only answer True, the probe's own import hiding the unbound
    # attribute it reports.
    via_attr = False
    try:
        import kvikio

        have["kvikio"] = True
        via_attr = hasattr(kvikio, "defaults")
        print(f"  kvikio    {getattr(kvikio, '__version__', '?')}")
    except ImportError as exc:
        print(f"  kvikio    NOT IMPORTABLE ({exc})")
        kvikio = None
    try:
        import cupy

        have["cupy"] = True
        print(
            f"  cupy      {cupy.__version__}  "
            f"cuda runtime {cupy.cuda.runtime.runtimeGetVersion()}"
        )
    except ImportError as exc:
        print(f"  cupy      NOT IMPORTABLE ({exc})")

    print("\n  The _gds_available check, step by step")
    if kvikio is None:
        print(
            "    kvikio absent -> _gds_available() is False, the host "
            "path is used."
        )
        return have

    # (1) the submodule bind: kvikio.defaults is a submodule, not an
    # attribute of the package, so a bare ``import kvikio`` does not
    # bind it (``via_attr``: sampled above, on that bare import).
    try:
        import kvikio.defaults as kvikio_defaults
    except ImportError as exc:
        print(f"    import kvikio.defaults FAILED ({exc}) -> host path.")
        return have
    print("    import kvikio.defaults as _   OK")
    print(f"    kvikio.defaults as attribute  {via_attr}")

    # (2) the driver gate.
    driver = NVFS_STATS.exists()
    print(f"    nvidia-fs driver loaded       {driver}")

    # (3) the compat mode.  A CompatMode enum, not a bool.
    try:
        mode = kvikio_defaults.get("compat_mode")
        not_compat = mode is not type(mode).ON
    except (AttributeError, KeyError, TypeError) as exc:
        print(f"    compat mode unreadable ({exc}) -> host path.")
        return have
    print(f"    compat mode                   {mode!r}")
    print(f"    type                          {type(mode).__name__}")
    print(f"    type(mode).ON                 {type(mode).ON!r}")
    print(
        f"    bool(mode)                    {bool(mode)}   <- what a "
        "bare truth test would have seen"
    )
    live = have["cupy"] and driver and not_compat
    print(f"    cupy imports                  {have['cupy']}")
    print(f"    _gds_available()              {live}")
    if not have["cupy"]:
        print(
            "    VERDICT: no cupy to wrap the device buffers with -> host "
            "path."
        )
    elif not driver:
        print(
            "    VERDICT: no nvidia-fs, so kvikIO would run its compat "
            "shim, not GDS.\n             The host path is the right "
            "answer here and is what runs."
        )
    elif not not_compat:
        print(
            "    VERDICT: compat mode is explicitly ON -> host path "
            "(set KVIKIO_COMPAT_MODE=off\n             or =auto to let "
            "GDS engage)."
        )
    else:
        print(
            "    VERDICT: GDS is LIVE on this node -- driver present and "
            "compat not ON.\n             Confirm with the counter diff "
            "below, which is the only proof."
        )
    print("\n  kvikio.defaults:")
    _defaults_dump(kvikio)
    return have


def _gds_engaged(path: Path, nbytes: int = 1 << 20) -> None:
    """Diff the nvidia-fs counters across one kvikIO write and read."""
    print("\n  GDS engagement probe (nvidia-fs counter diff)")
    try:
        import cupy as cp
        import kvikio
    except ImportError as exc:
        print(f"    skipped ({exc})")
        return
    before = _nvfs_counters()
    probe = path / "_gds_engagement_probe.bin"
    try:
        # Raises where the node's GPUs are hidden from this process.
        buf = cp.ones(nbytes // 8, dtype=cp.float64)
        with kvikio.CuFile(str(probe), "w") as f:
            f.write(buf)
        with kvikio.CuFile(str(probe), "r") as f:
            f.read(buf)
    except Exception as exc:
        print(f"    transfer failed: {type(exc).__name__}: {exc}")
        return
    finally:
        probe.unlink(missing_ok=True)
    after = _nvfs_counters()
    moved = {
        k: (before.get(k, 0), v)
        for k, v in after.items()
        if v != before.get(k, 0)
    }
    if not before and not after:
        print(
            "    no nvidia-fs stats -> cannot distinguish; treat the "
            "Part B numbers\n    as the evidence instead."
        )
    elif moved:
        print(f"    {len(moved)} counters moved -> GDS is ENGAGED")
        for k, (b, a) in list(moved.items())[:12]:
            print(f"      {k:32} {b} -> {a}")
    else:
        print(
            "    no counter moved -> the transfer went through the "
            "COMPAT (POSIX) path"
        )


# ── Part B: the span-pattern benchmark ───────────────────────────────


def _plan(span_bytes: int, total_bytes: int, max_spans: int, stride: int):
    """``(nspans, file_bytes, offsets)`` for one span pattern."""
    nspans = max(1, min(max_spans, total_bytes // span_bytes))
    offsets = [i * span_bytes * stride for i in range(nspans)]
    return nspans, offsets[-1] + span_bytes, offsets


def _fill_host(nspans: int, span_bytes: int):
    """A deterministic host buffer of ``nspans`` distinct spans."""
    import numpy as np

    a = np.arange(nspans * (span_bytes // 8), dtype=np.int64)
    return a


def _fsync(path: Path) -> None:
    """Force the write out -- timed, like the POSIX engines' fsync."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _drop_cache(path: Path) -> None:
    """Best-effort page-cache eviction (a no-op on some filesystems)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def _set_kvikio_threads(n: int) -> str:
    """Set the kvikIO thread-pool size across API generations."""
    import kvikio

    d = kvikio.defaults
    for attempt in ("set_num_threads", "num_threads_reset"):
        fn = getattr(d, attempt, None)
        if callable(fn):
            try:
                fn(n)
                return attempt
            except Exception:
                pass
    setter = getattr(d, "set", None)
    if callable(setter):
        try:
            setter({"num_threads": n})
            return "set"
        except Exception:
            pass
    return "FAILED (set KVIKIO_NTHREADS in the environment instead)"


def _settle() -> None:
    """Wait for CuPy's queued work: its copies and fills return early.

    A kvikIO transfer is not ordered with CuPy's stream, so one started
    before the fill or the copy it depends on is done could move, or be
    overwritten by, the wrong bytes.
    """
    import cupy as cp

    cp.cuda.get_current_stream().synchronize()


def _run_write(engine, path, dev, host, offsets, span_elems, depth):
    """One timed write pass; returns seconds."""
    span_bytes = span_elems * 8
    t0 = time.perf_counter()
    if engine == "posix":
        fd = os.open(path, os.O_WRONLY | os.O_CREAT)
        try:
            mv = memoryview(host).cast("B")
            for i, off in enumerate(offsets):
                os.pwrite(fd, mv[i * span_bytes : (i + 1) * span_bytes], off)
            os.fsync(fd)
        finally:
            os.close(fd)
    elif engine == "buffered":
        # `_write_chunks_host` verbatim minus the staging: one buffered
        # `r+b` handle, `seek` then `write` per span.  Paired with
        # `posix` (same bytes via `os.pwrite`) it prices the Python
        # buffered-I/O layer alone -- a `seek` on a BufferedRandom
        # flushes, and can read back the block it lands in.
        fd = os.open(path, os.O_RDWR | os.O_CREAT)
        with os.fdopen(fd, "r+b") as f:
            mv = memoryview(host).cast("B")
            for i, off in enumerate(offsets):
                f.seek(off)
                f.write(mv[i * span_bytes : (i + 1) * span_bytes])
            f.flush()
            os.fsync(f.fileno())
    elif engine == "host":
        import cupy as cp

        fd = os.open(path, os.O_WRONLY | os.O_CREAT)
        try:
            for i, off in enumerate(offsets):
                chunk = cp.asnumpy(dev[i * span_elems : (i + 1) * span_elems])
                os.pwrite(fd, memoryview(chunk).cast("B"), off)
            os.fsync(fd)
        finally:
            os.close(fd)
    else:
        import kvikio

        with kvikio.CuFile(str(path), "w") as f:
            if engine == "contig":
                f.write(dev)
            elif engine == "blocking":
                for i, off in enumerate(offsets):
                    f.write(
                        dev[i * span_elems : (i + 1) * span_elems],
                        file_offset=off,
                    )
            else:  # pwrite:D
                futures = []
                for i, off in enumerate(offsets):
                    futures.append(
                        f.pwrite(
                            dev[i * span_elems : (i + 1) * span_elems],
                            file_offset=off,
                        )
                    )
                    if len(futures) >= depth:
                        for fu in futures:
                            fu.get()
                        futures.clear()
                for fu in futures:
                    fu.get()
        # Timed, so every engine is compared at the same durability:
        # the POSIX ones fsync inside their own block above.
        _fsync(path)
    return time.perf_counter() - t0


def _run_read(engine, path, dev, host, offsets, span_elems, depth):
    """One timed read pass into a zeroed buffer; returns (sec, ok)."""
    import numpy as np

    span_bytes = span_elems * 8
    if engine in ("posix", "buffered"):
        got = np.zeros_like(host)
    else:
        dev.fill(0)
        _settle()
    t0 = time.perf_counter()
    if engine == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            mv = memoryview(got).cast("B")
            for i, off in enumerate(offsets):
                mv[i * span_bytes : (i + 1) * span_bytes] = os.pread(
                    fd, span_bytes, off
                )
        finally:
            os.close(fd)
    elif engine == "buffered":
        with open(path, "rb") as f:
            mv = memoryview(got).cast("B")
            for i, off in enumerate(offsets):
                f.seek(off)
                mv[i * span_bytes : (i + 1) * span_bytes] = f.read(span_bytes)
    elif engine == "host":
        import cupy as cp

        fd = os.open(path, os.O_RDONLY)
        try:
            for i, off in enumerate(offsets):
                chunk = np.frombuffer(
                    os.pread(fd, span_bytes, off), dtype=np.int64
                )
                dev[i * span_elems : (i + 1) * span_elems] = cp.asarray(chunk)
            _settle()
        finally:
            os.close(fd)
    else:
        import kvikio

        with kvikio.CuFile(str(path), "r") as f:
            if engine == "contig":
                f.read(dev)
            elif engine == "blocking":
                for i, off in enumerate(offsets):
                    f.read(
                        dev[i * span_elems : (i + 1) * span_elems],
                        file_offset=off,
                    )
            else:
                futures = []
                for i, off in enumerate(offsets):
                    futures.append(
                        f.pread(
                            dev[i * span_elems : (i + 1) * span_elems],
                            file_offset=off,
                        )
                    )
                    if len(futures) >= depth:
                        for fu in futures:
                            fu.get()
                        futures.clear()
                for fu in futures:
                    fu.get()
    sec = time.perf_counter() - t0
    if engine in ("posix", "buffered"):
        ok = bool(np.array_equal(got, host))
    else:
        import cupy as cp

        ok = bool(cp.asnumpy(dev == cp.asarray(host)).all())
    return sec, ok


def _part_b(outdir: Path, args, have: dict) -> bool:
    """Time every engine on every span pattern; whether all read right."""
    right = True
    print("\n" + "=" * 72)
    print("PART B -- the span pattern, engine by engine")
    print("=" * 72)
    print("  In the solver layout a device's bytes are `nspans` spans of")
    print("  `span` bytes, every `stride`-th block of the file (stride =")
    print("  np1): k_x, the file's fastest axis, is sharded.  A snapshot")
    print("  writes one slab per component instead (Part C).")
    engines = ["posix", "buffered"]
    if have.get("cupy"):
        engines.append("host")
    if have.get("kvikio") and have.get("cupy"):
        engines += (
            ["blocking"]
            + [
                f"pwrite:{d}"
                for d in (int(v) for v in args.depths.split(",") if v.strip())
            ]
            + ["contig"]
        )
    print(f"  engines: {', '.join(engines)}")
    path = outdir / "gds_probe_span.bin"
    for span_bytes in (int(v) for v in args.spans.split(",") if v.strip()):
        if span_bytes % 8:
            raise SystemExit("span bytes must be a multiple of 8")
        for stride in (int(v) for v in args.strides.split(",") if v.strip()):
            nspans, file_bytes, offsets = _plan(
                span_bytes, args.total_mb * MIB, args.max_spans, stride
            )
            vol = nspans * span_bytes
            print(
                f"\n  span {span_bytes:>8} B   stride {stride}   "
                f"{nspans} spans   {vol / MIB:.1f} MiB   "
                f"file {file_bytes / MIB:.1f} MiB"
            )
            host = _fill_host(nspans, span_bytes)
            dev = None
            span_elems = span_bytes // 8
            base_w = base_r = None
            print(
                f"    {'engine':12} {'write':>10} {'GiB/s':>8} "
                f"{'us/span':>9}   {'read':>10} {'GiB/s':>8} "
                f"{'us/span':>9}  ok"
            )
            for eng in engines:
                depth = int(eng.split(":")[1]) if ":" in eng else 1
                if eng == "contig" and stride != 1:
                    continue  # not a layout this pattern can produce
                offs = [0] if eng == "contig" else offsets
                if have.get("cupy"):
                    import cupy as cp

                    # Afresh: a read that fails leaves it part-filled.
                    dev = cp.asarray(host)
                    _settle()
                try:
                    tw = min(
                        _run_write(
                            eng, path, dev, host, offs, span_elems, depth
                        )
                        for _ in range(args.reps)
                    )
                    reads = []
                    for _ in range(args.reps):
                        _drop_cache(path)
                        reads.append(
                            _run_read(
                                eng, path, dev, host, offs, span_elems, depth
                            )
                        )
                    tr = min(sec for sec, _ in reads)
                    ok = all(good for _, good in reads)
                    right &= ok
                except Exception as exc:
                    print(f"    {eng:12} FAILED {type(exc).__name__}: {exc}")
                    right = False
                    continue
                if eng == "blocking":
                    base_w, base_r = tw, tr
                print(
                    f"    {eng:12} {tw * 1e3:9.2f}ms "
                    f"{vol / tw / GIB:8.2f} {tw / nspans * 1e6:9.2f}   "
                    f"{tr * 1e3:9.2f}ms {vol / tr / GIB:8.2f} "
                    f"{tr / nspans * 1e6:9.2f}  {'OK' if ok else 'BAD'}"
                )
            if base_w:
                print(
                    f"    (blocking, one call at a time as the snapshot "
                    f"writer makes them: {base_w * 1e3:.2f} ms write / "
                    f"{base_r * 1e3:.2f} ms read is what queueing would "
                    f"improve on)"
                )
            del host
            if dev is not None:
                del dev
                import cupy as cp

                cp.get_default_memory_pool().free_all_blocks()
    path.unlink(missing_ok=True)
    return right


# ── Part C: the real snapshot path ───────────────────────────────────


def _span_census(comp_shape) -> str:
    """How many spans, and how big, the I/O layout gives this mesh.

    The line should read a handful of tens-of-MiB slabs, not ~1e5 spans
    of 512 B: ``n_components * ndev`` on every mesh (the ``snapshot``
    module docstring, "I/O granularity and memory"), only their *size*
    varying with the grid.
    """
    from dnsjax import snapshot as snap

    a_true, kz_true, kx_true = comp_shape
    ndev = snap._n_devices()
    local = snap._io_local_shape(a_true, kz_true, kx_true)
    itemsize = snap._np_dtype(snap._zarr3_dtype_name()).itemsize
    n, elems = 0, 0
    for flat in range(ndev):
        _a_start, na = snap._a_ranges(flat, a_true, ndev)
        if na == 0:
            continue
        n += 1
        elems += na * kz_true * kx_true
    n *= snap._n_components()
    elems *= snap._n_components()
    mean = elems * itemsize / max(n, 1)
    return (
        f"{n} slabs of {mean / MIB:.2f} MiB mean "
        f"({n // max(ndev, 1)} per device; local buffer "
        f"{local[1]} x {local[2]} x {local[3]})"
    )


def _reshard_bench(state, reps: int = 3) -> bool:
    """Is the reshard bound by the fabric, or by how it is expressed?

    Returns whether every route ran.  Three numbers answer the question:

    - the shipped path -- one jitted program, one mesh axis per leg;
    - the same two moves **eagerly** (a ``jax.device_put`` per leg),
      which the runtime redistributes piece by piece instead of
      emitting a collective (measured: the ``snapshot`` Design notes,
      "One jitted reshard");
    - a **raw device->device copy** of one shard, i.e. what the fabric
      can do.  If the shipped path is near it, there is nothing left
      to win here.

    The rates are per device, each sending what it does not keep.
    """
    import jax
    from jax import numpy as jnp
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from dnsjax import snapshot as snap
    from dnsjax.sharding import sharding

    ndev = snap._n_devices()
    if ndev == 1:
        return True
    nbytes = int(state.size) * state.dtype.itemsize
    a_true = state.shape[1]
    a_pad = snap._a_local(a_true, ndev) * ndev
    io_sharding = NamedSharding(sharding.mesh, snap._io_spec())
    mid_sharding = NamedSharding(
        sharding.mesh, P(None, sharding.a0, None, sharding.a1)
    )
    pad_w = [(0, 0)] * state.ndim
    pad_w[1] = (0, a_pad - a_true)
    # One leg per mesh axis (``snapshot._via_mid``), in each of which a
    # device keeps one block of its share and sends the others.
    shape = (sharding.np0, sharding.np1)
    sent = nbytes / ndev * sum(1.0 - 1.0 / n for n in shape)

    def _drain(fn):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        return time.perf_counter() - t0

    def _timed(fn, label, moved) -> bool:
        try:
            jax.block_until_ready(fn())  # warm / compile
            best = min(_drain(fn) for _ in range(max(1, reps)))
        except Exception as exc:
            print(f"    {label:34} FAILED {type(exc).__name__}: {exc}")
            return False
        print(
            f"    {label:34} {best * 1e3:8.2f} ms"
            f"   {moved / best / GIB:7.2f} GiB/s"
        )
        return True

    print(f"\n  reshard, three ways ({sent / MIB:.1f} MiB sent per device):")
    ran = _timed(
        lambda: snap._to_io_layout(state),
        "shipped (one jitted program)",
        sent,
    )

    def _eager():
        x = jnp.pad(state, pad_w) if a_pad != a_true else state
        x = jax.device_put(x, mid_sharding)
        return jax.device_put(x, io_sharding)

    ran &= _timed(_eager, "same moves, eager device_put", sent)

    devs = list(sharding.mesh.devices.flat)
    src = state.addressable_shards[0].data
    shard_bytes = int(src.size) * src.dtype.itemsize
    ran &= _timed(
        lambda: jax.device_put(src, devs[1]),
        f"raw device->device ({shard_bytes / MIB:.0f} MiB)",
        shard_bytes,
    )
    return ran


def _part_c(args, outdir: Path) -> bool:
    """Time the real snapshot path; whether it reads back what it wrote."""
    import jax
    import numpy as np

    from dnsjax import snapshot as snap
    from dnsjax.parameters import params
    from dnsjax.snapshot_meta import snapshot_component_offsets

    print("\n" + "=" * 72)
    print("PART C -- the real snapshot path")
    print("=" * 72)
    m = _import_flow(args.system)
    from dnsjax.ic.random_field import generate_random_state

    to_solver = getattr(m, "to_solver_basis", None)
    state = generate_random_state(
        params.init.random_amplitude,
        params.init.random_smoothness,
        params.init.random_wall_smoothness,
        params.init.random_wall_confinement,
        IC_SEED,
        params.init.random_mean_flow,
    )
    if to_solver is not None:
        state = to_solver(state)
    jax.block_until_ready(state)
    path = outdir / "gds_probe_snapshot.tar"
    nbytes = int(np.prod(state.shape)) * state.dtype.itemsize
    print(
        f"  system {args.system}  state {tuple(state.shape)} "
        f"{state.dtype}  {nbytes / MIB:.1f} MiB"
    )
    print(
        f"  mesh np0={params.dist.np0} np1={params.dist.np1}  "
        f"devices {len(jax.devices())}"
    )
    print(f"  I/O layout: {_span_census(snap._true_spec_shape())}")

    # The reshard's *first* call, on its own: XLA compiles the
    # collective program and the runtime brings up its communicators.
    # Both are once per process, and a real run pays the second at its
    # first time step -- long before any snapshot -- so the cold-save
    # number below excludes it.
    t0 = time.perf_counter()
    jax.block_until_ready(snap._to_io_layout(state))
    t_first_reshard = time.perf_counter() - t0
    print(
        f"  first reshard (compile + comms)   "
        f"{t_first_reshard * 1e3:9.2f} ms   [one-time]"
    )

    t0 = time.perf_counter()
    snap.save_snapshot(state, 0.0, 0, path)
    t_save = time.perf_counter() - t0
    print(
        f"  save_snapshot (skeleton + write)  {t_save * 1e3:9.2f} ms"
        f"   {nbytes / t_save / GIB:6.2f} GiB/s"
    )

    # A second save: the first one pays TensorStore's import (the
    # zarr.json round-trip goes through it), which a long run pays
    # once.  The warm number is what each later snapshot costs.
    t0 = time.perf_counter()
    snap.save_snapshot(state, 0.0, 0, path)
    t_save_warm = time.perf_counter() - t0
    print(
        f"  save_snapshot (2nd call, warm)    {t_save_warm * 1e3:9.2f} ms"
        f"   {nbytes / t_save_warm / GIB:6.2f} GiB/s"
    )

    t0 = time.perf_counter()
    back, _t, _it = snap.load_snapshot(path)
    jax.block_until_ready(back)
    t_load = time.perf_counter() - t0
    same = bool(np.array_equal(np.asarray(back), np.asarray(state)))
    print(
        f"  load_snapshot                     {t_load * 1e3:9.2f} ms"
        f"   {nbytes / t_load / GIB:6.2f} GiB/s   round-trip "
        f"{'OK' if same else 'MISMATCH'}"
    )

    # The write engine alone, without the tar skeleton, the offset
    # re-read or the reshard (the module docstring's split).
    comp_shape = snap._true_spec_shape()
    itemsize = snap._np_dtype(snap._zarr3_dtype_name()).itemsize
    offsets = snapshot_component_offsets(path)
    t0 = time.perf_counter()
    io_state = snap._to_io_layout(state)
    jax.block_until_ready(io_state)
    t_reshard = time.perf_counter() - t0
    write_fn = (
        snap._write_chunks_gds
        if snap._gds_available()
        else snap._write_chunks_host
    )
    t0 = time.perf_counter()
    write_fn(io_state, path, offsets, comp_shape, itemsize)
    t_write = time.perf_counter() - t0
    print(
        f"  {write_fn.__name__:33} {t_write * 1e3:9.2f} ms"
        f"   {nbytes / t_write / GIB:6.2f} GiB/s"
    )

    # Everything save_snapshot does that is not the write.  Once the
    # spans are big this is the *dominant* term on a small mesh, so it
    # is attributed rather than lumped: the zarr.json round-trip goes
    # through TensorStore in a throwaway directory, the skeleton
    # sparse-reserves the whole archive, and the offsets come back
    # through ``tarfile``.
    dtype_name = snap._zarr3_dtype_name()
    on_disk = (snap._n_components(), *comp_shape)
    skel = outdir / "gds_probe_skeleton.tar"
    t0 = time.perf_counter()
    zarr_bytes = snap._zarr_json_bytes(on_disk, (1, *comp_shape), dtype_name)
    t_zarr = time.perf_counter() - t0
    t0 = time.perf_counter()
    meta_bytes = json.dumps(snap._metadata(0.0, 0, 0), default=str).encode()
    t_meta = time.perf_counter() - t0
    t0 = time.perf_counter()
    snap._write_tar_skeleton(
        skel,
        comp_shape,
        itemsize,
        meta_bytes,
        [("state", snap._n_components(), zarr_bytes)],
    )
    t_skel = time.perf_counter() - t0
    t0 = time.perf_counter()
    snapshot_component_offsets(skel)
    t_off = time.perf_counter() - t0
    skel.unlink(missing_ok=True)
    other = t_save_warm - t_write
    print(
        f"  (warm save) - write               {other * 1e3:9.2f} ms"
        f"   [cold save - write = {(t_save - t_write) * 1e3:.1f} ms;"
        f" the difference is one-time: TensorStore's import and the"
        f" git subprocess -- the reshard's compile is the line above]"
    )
    for label, val in (
        ("zarr.json (TensorStore)", t_zarr),
        ("metadata (JSON dump)", t_meta),
        ("tar skeleton (sparse)", t_skel),
        ("component offsets (tarfile)", t_off),
        ("reshard to the I/O layout", t_reshard),
    ):
        print(
            f"    {label:31} {val * 1e3:8.2f} ms"
            f"  {100.0 * val / max(other, 1e-9):5.1f}% of it"
        )
    ran = _reshard_bench(state, args.reps)
    back, _t, _it = snap.load_snapshot(path)
    ok = bool(np.array_equal(np.asarray(back), np.asarray(state)))
    print(f"  re-read after the isolated write: {'OK' if ok else 'WRONG'}")
    path.unlink(missing_ok=True)
    return same and ok and ran


def _import_flow(system: str):
    if system == "plane-couette":
        from dnsjax.flows.wall_bounded import plane_couette as m
    elif system == "plane-poiseuille":
        from dnsjax.flows.wall_bounded import plane_poiseuille as m
    elif system == "pipe":
        from dnsjax.flows.wall_bounded import pipe as m
    else:
        raise SystemExit(f"unsupported system: {system}")
    return m


# ── main ─────────────────────────────────────────────────────────────


def _configure(args) -> None:
    """Params + backend for Part C (before any sharding import)."""
    from dnsjax.bootstrap import configure_jax_platform
    from dnsjax.parameters import (
        Parameters,
        padded_res,
        params,
        update_parameters,
        validate_parameters,
    )

    params.dist.np0 = args.np0
    params.dist.np1 = args.np1
    params.phys.system = args.system
    params.phys.re = 400.0
    params.res.nx = args.nx
    params.res.ny = args.ny
    params.res.nz = args.nz
    params.res.double_precision = True
    update_parameters(Parameters())
    validate_parameters()
    padded_res.set_padded_resolution(params)
    configure_jax_platform(args.platform)


def main() -> None:
    from dnsjax.bootstrap import _VALID_PLATFORMS

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--outdir",
        default=".",
        help="scratch directory on the filesystem the runs write to",
    )
    ap.add_argument(
        "--env-only",
        action="store_true",
        help="Part A only (no I/O benchmark)",
    )
    ap.add_argument(
        "--end-to-end",
        action="store_true",
        help="also run Part C (needs JAX + a GPU)",
    )
    ap.add_argument(
        "--end-to-end-only",
        action="store_true",
        help="Part C only -- skip the span sweep, which is the "
        "expensive part and does not change between meshes",
    )
    ap.add_argument(
        "--spans",
        default=DEFAULT_SPANS,
        help="span sizes in bytes, comma-separated",
    )
    ap.add_argument(
        "--strides",
        default="1,4",
        help="file stride in spans (= np1), comma-separated",
    )
    ap.add_argument(
        "--depths",
        default=DEFAULT_DEPTHS,
        help="pwrite/pread queue depths, comma-separated",
    )
    ap.add_argument(
        "--total-mb",
        type=int,
        default=256,
        help="volume per timed pass (capped by --max-spans)",
    )
    ap.add_argument(
        "--max-spans",
        type=int,
        default=200_000,
        help="cap on spans per pass (small spans get slow)",
    )
    ap.add_argument(
        "--reps",
        type=int,
        default=3,
        help="timed repeats per engine (the min is reported)",
    )
    ap.add_argument(
        "--kvikio-threads",
        type=int,
        default=0,
        help="kvikIO thread-pool size (0 = leave the default).  Queue "
        "depth without threads may not help; KVIKIO_NTHREADS in the "
        "environment does the same thing.",
    )
    ap.add_argument(
        "--system",
        default="plane-couette",
        help="Part C flow: plane-couette/plane-poiseuille/pipe",
    )
    ap.add_argument("--ny", type=int, default=193)
    ap.add_argument("--nx", type=int, default=256)
    ap.add_argument("--nz", type=int, default=256)
    ap.add_argument("--np0", type=int, default=1)
    ap.add_argument("--np1", type=int, default=1)
    ap.add_argument(
        "--dist.platform",
        dest="platform",
        default="cuda",
        choices=_VALID_PLATFORMS,
        help="JAX backend for Part C (default cuda)",
    )
    ap.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="GPU-less self-check: Part B's POSIX engines and Part C on "
        "CPU, tiny volume (validates the harness, not the storage)",
    )
    args = ap.parse_args()

    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    if args.cpu_smoke:
        args.spans, args.strides, args.total_mb = "512,65536", "1,4", 4
        args.reps, args.max_spans = 2, 2000
        # Part C too, on CPU at a tiny resolution: all of it, the params
        # layering included, but the reshard comparison, which needs two
        # devices.
        args.end_to_end, args.platform = True, "cpu"
        args.ny, args.nx, args.nz = 17, 8, 8

    have = _part_a(outdir)
    if have.get("kvikio") and args.kvikio_threads:
        how = _set_kvikio_threads(args.kvikio_threads)
        print(f"\n  kvikio num_threads -> {args.kvikio_threads} via {how}")
    if have.get("kvikio") and have.get("cupy") and not args.cpu_smoke:
        _gds_engaged(outdir)
    if args.env_only:
        return
    right = True
    if not args.end_to_end_only:
        right &= _part_b(outdir, args, have)
    if args.end_to_end or args.end_to_end_only:
        _configure(args)
        right &= _part_c(args, outdir)
    if not right:
        print(
            "\nFAIL: a transfer failed, or a read did not return what was "
            "written (FAILED, BAD and WRONG above)."
        )
        sys.exit(1)
    if args.cpu_smoke:
        print("\n--cpu-smoke PASS: harness runs end-to-end.")


if __name__ == "__main__":
    main()
