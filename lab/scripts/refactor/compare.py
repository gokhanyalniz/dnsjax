#!/usr/bin/env python3
"""Diff two captures written by ``capture.py``.

Usage::

    compare.py REF NEW [--allow REGEX ...] [--reorder REGEX ...]
                       [--only REGEX] [--logs] [--rtol R] [--atol A]

What counts as equal:

- texts: byte-identical stdout, the same exit code;
- snapshot tars: every member byte-identical, except
  ``_dnsjax_meta.json``, compared as JSON without its volatile keys
  (``git_hash``, timestamps, host names) and with the capture roots
  replaced by a placeholder;
- ``.dat`` / ``.bin`` / ``.txt`` / ``.npy`` / ``.csv``: byte-identical;
  ``.npz``: array by array;
- other ``.json`` sidecars: as JSON, without the volatile keys;
- the status files: their ``reason`` / ``exit`` / ``snapshot`` lines;
- the HLO fingerprints and the analysis views in ``manifest.json``.

``--allow REGEX`` names differences already reviewed (matched against
the reported line): they are listed, but do not fail the comparison.
``--reorder REGEX`` accepts a text whose lines are the same lines in
another order, for the texts it names (a flow list that changed order,
say).  ``--only REGEX`` restricts the report to the runs and texts it
names.  Exit status 1 on any unallowed difference, and where there is
nothing to compare: no text or run that the captures hold and ``--only``
names.

``--logs`` compares what each run printed as well (``out.log``, both
streams), line by line, once :data:`LOG_MASKS` has blanked what differs
between two runs of one tree: dates, durations and rates, memory
figures, the code version, the capture root.  A run whose processes
splice their lines has no such order, so it needs one-process runs,
which the capture's are.

``--rtol R`` (with ``--atol A``, default 0) is for a change that may
move round-off and nothing else, such as another JAX version: floating
point numbers then agree within ``A + R * scale``, everything else as
above.  The scale is the largest magnitude of what the numbers are
stored with: a snapshot's array with all its components, one array of an
``.npz``, a ``.dat`` column, a ``.bin`` stream; a number in a JSON
sidecar or a ``.txt`` summary is its own scale.  Text also gets one unit
in its last printed digit, which a round-off change can flip.  ``A`` is
for quantities that are round-off themselves (a stepping error, a mean
that vanishes by symmetry).  The largest deviations are printed whether
or not they pass, so the tolerance can be judged against them.  The
analysis views are hashes, which no tolerance applies to: they are left
to the snapshots they are computed from.  The HLO fingerprints are still
compared; pass ``--allow ': hlo '`` where the compiler changed.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import tarfile
from pathlib import Path

import numpy as np

VOLATILE = {
    "git_hash",
    "created",
    "started",
    "finished",
    "timestamp",
    "hostname",
    "host",
    "wall_time",
    "wall_seconds",
    "elapsed",
    "date",
    "time_created",
    "dnsjax_version",
}


ROOTS: list[str] = []


#: ``(rtol, atol)`` under ``--rtol``; ``None`` compares exactly.
TOL: tuple[float, float] | None = None
#: ``(deviation / scale, deviation, where)`` of every inexact agreement.
WORST: list[tuple[float, float, str]] = []


def _numbers_diff(a, b, where: str, scale=None, unit=0.0) -> str | None:
    """What separates two arrays, or ``None`` where they agree.

    *scale* defaults to the largest magnitude of *a*; *unit* is an extra
    allowance per element (the last printed digit of a text).
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"{a.dtype}{a.shape} -> {b.dtype}{b.shape}"
    inexact = a.dtype.kind in "fc"
    if np.array_equal(a, b, equal_nan=inexact):
        return None
    if TOL is None or not inexact:
        return "differs"
    finite = np.isfinite(a)
    if not np.array_equal(finite, np.isfinite(b)) or not np.array_equal(
        a[~finite], b[~finite], equal_nan=True
    ):
        return "differs in its non-finite entries"
    unit = np.broadcast_to(unit, a.shape)[finite]
    a, b = a[finite], b[finite]
    if scale is None:
        scale = float(np.abs(a).max())
    dev = np.abs(a - b)
    worst = float(dev.max())
    ratio = worst / scale if scale else np.inf
    WORST.append((ratio, worst, where))
    if (dev <= TOL[1] + TOL[0] * scale + unit).all():
        return None
    return f"differs by {worst:.1e}, {ratio:.1e} of its scale"


#: A number as the text outputs print it.
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")


def _last_digit(token: str) -> float:
    """One unit in the last printed digit of *token* (0 for an integer)."""
    mantissa, _, exponent = token.lower().partition("e")
    if "." not in mantissa and not exponent:
        return 0.0
    decimals = len(mantissa.partition(".")[2])
    # A little over one unit: the difference of two printed numbers
    # carries its own rounding.
    return 1.001 * 10.0 ** (int(exponent or 0) - decimals)


def _text_diff(a: str, b: str, where: str) -> list[str]:
    """Two texts whose words agree and whose numbers agree within TOL.

    A ``.dat`` stream is compared by column, any other text number by
    number.
    """
    # Whitespace aside: a sign that flips at round-off moves the padding.
    if _NUMBER.sub("#", a).split() != _NUMBER.sub("#", b).split():
        return ["text differs"]
    if where.endswith(".dat"):
        heads = [
            [ln for ln in t.splitlines() if ln[:1] == "#"] for t in (a, b)
        ]
        if heads[0] != heads[1]:
            return ["header differs"]
        rows = [
            [ln.split() for ln in t.splitlines() if ln[:1] != "#" and ln]
            for t in (a, b)
        ]
        if len({len(r) for r in rows[0] + rows[1]}) > 1:
            return ["columns differ"]
        if len(rows[0]) != len(rows[1]):
            return [f"{len(rows[0])} -> {len(rows[1])} rows"]
        columns = [list(zip(*r, strict=True)) for r in rows]
        groups = list(zip(*columns, strict=True))
    else:
        found = _NUMBER.findall(a), _NUMBER.findall(b)
        groups = [((x,), (y,)) for x, y in zip(*found, strict=True)]
    out = []
    for n, (x, y) in enumerate(groups):
        if x == y:
            continue
        unit = np.maximum(
            [_last_digit(t) for t in x], [_last_digit(t) for t in y]
        )
        d = _numbers_diff(
            np.array(x, float), np.array(y, float), f"{where} [{n}]", unit=unit
        )
        if d:
            out.append(
                f"column {n} {d}" if len(x) > 1 else f"{x[0]} -> {y[0]}"
            )
    return out


def _strip(obj):
    if isinstance(obj, str):
        for root in ROOTS:
            obj = obj.replace(root, "<CAPTURE>")
        return obj
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _json_diff(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a:
                out.append(f"{path}.{k}: added {str(b[k])[:80]}")
            elif k not in b:
                out.append(f"{path}.{k}: removed {str(a[k])[:80]}")
            else:
                out += _json_diff(a[k], b[k], f"{path}.{k}")
        return out
    if TOL and isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} -> {len(b)}"]
        return [
            d
            for n, (x, y) in enumerate(zip(a, b, strict=True))
            for d in _json_diff(x, y, f"{path}[{n}]")
        ]
    if TOL and isinstance(a, float) and isinstance(b, float):
        d = _numbers_diff(a, b, f"json {path}")
        return [f"{path}: {a} -> {b} ({d})"] if d else []
    if a != b:
        return [f"{path}: {str(a)[:80]} -> {str(b)[:80]}"]
    return []


def _tar_arrays(tf: tarfile.TarFile, names) -> dict[str, np.ndarray]:
    """The Zarr arrays of an open snapshot, their chunks in name order."""
    arrays = {}
    for name in names:
        prefix, _, leaf = name.rpartition("/")
        if leaf != "zarr.json" or not prefix:
            continue
        head = json.loads(tf.extractfile(names[name]).read())
        if head.get("node_type") != "array":
            continue
        chunks = sorted(n for n in names if n.startswith(f"{prefix}/c/"))
        arrays[prefix] = np.frombuffer(
            b"".join(tf.extractfile(names[n]).read() for n in chunks),
            dtype=np.dtype(head["data_type"]).newbyteorder("<"),
        )
    return arrays


def cmp_tar(a: Path, b: Path) -> list[str]:
    out = []
    with tarfile.open(a) as ta, tarfile.open(b) as tb:
        ma = {m.name: m for m in ta.getmembers() if m.isfile()}
        mb = {m.name: m for m in tb.getmembers() if m.isfile()}
        close: set[str] = set()
        if TOL:
            xa, xb = _tar_arrays(ta, ma), _tar_arrays(tb, mb)
            for key in sorted(set(xa) & set(xb)):
                d = _numbers_diff(xa[key], xb[key], f"{a.name} {key}")
                if d:
                    out.append(f"array {key} {d}")
                close |= {n for n in ma if n.startswith(f"{key}/c/")}
        for name in sorted(set(ma) | set(mb)):
            if name not in ma or name not in mb:
                out.append(
                    f"member {name} only in {'new' if name in mb else 'ref'}"
                )
                continue
            if name in close:
                continue
            da = ta.extractfile(ma[name]).read()
            db = tb.extractfile(mb[name]).read()
            if name.endswith("_dnsjax_meta.json"):
                out += [
                    f"meta{d}"
                    for d in _json_diff(
                        _strip(json.loads(da)), _strip(json.loads(db))
                    )
                ]
            elif TOL and name.endswith("_stats.json"):
                out += [
                    f"stats{d}"
                    for d in _json_diff(json.loads(da), json.loads(db))
                ]
            elif da != db:
                out.append(f"member {name} differs")
    return out


def cmp_npz(a: Path, b: Path) -> list[str]:
    za, zb = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
    out = []
    for k in sorted(set(za.files) | set(zb.files)):
        if k not in za.files or k not in zb.files:
            out.append(f"array {k} only in one")
        elif d := _numbers_diff(za[k], zb[k], f"{a.name} {k}"):
            out.append(f"array {k} {d}")
    return out


def cmp_status(a: Path, b: Path) -> list[str]:
    def keep(p):
        return [
            ln
            for ln in p.read_text().splitlines()
            if ln.split(":")[0] in ("reason", "exit", "snapshot")
        ]

    return [] if keep(a) == keep(b) else ["status lines differ"]


def cmp_file(a: Path, b: Path) -> list[str]:
    if a.name in ("FINISHED", "STOPPED", "TERMINATED", "RUNNING"):
        return cmp_status(a, b)
    if a.suffix == ".tar":
        return cmp_tar(a, b)
    if a.suffix == ".npz":
        return cmp_npz(a, b)
    if a.suffix == ".json":
        return _json_diff(
            _strip(json.loads(a.read_text())),
            _strip(json.loads(b.read_text())),
        )
    if a.read_bytes() == b.read_bytes():
        return []
    if TOL and a.suffix in (".dat", ".txt"):
        return _text_diff(a.read_text(), b.read_text(), a.name)
    # A stream's records are its declared value type throughout, the time
    # included, in double precision only.
    head = a.with_suffix(".json")
    if (
        TOL
        and a.suffix == ".bin"
        and head.is_file()
        and json.loads(head.read_text()).get("value_dtype", "<f8") == "<f8"
    ):
        d = _numbers_diff(np.fromfile(a, "<f8"), np.fromfile(b, "<f8"), a.name)
        return [d] if d else []
    return ["bytes differ"]


#: A hashed array in an analysis view.
_HASH = re.compile(r"[0-9a-f]{16}")


#: What a log says about the launch rather than the run, as ``(pattern,
#: replacement)`` applied in order to each line (:func:`_log_diffs`).
LOG_MASKS: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pattern), new)
    for pattern, new in (
        (r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(\.\d+)?", "<date>"),
        (r"(code version:|Code version:) \S+", r"\1 <hash>"),
        (r"(alive for|Ran for) [\d.]+s", r"\1 <time>"),
        (r"[-+.\de]+ (s/t|s/rhs|NP x s)\b", r"<rate> \1"),
        (
            r"(between host syncs:) [\d.]+ s, from it = \d+ to \d+",
            r"\1 <interval>",
        ),
        (r"[\d.]+ GiB", "<size> GiB"),
    )
)
#: Whether to compare the logs (``--logs``).
LOGS = False


def _log_lines(path: Path) -> list[str]:
    text = path.read_text(errors="replace")
    for root in ROOTS:
        text = text.replace(root, "<ROOT>")
    lines = text.splitlines()
    for pattern, new in LOG_MASKS:
        lines = [pattern.sub(new, line) for line in lines]
    return lines


def _log_diffs(a: Path, b: Path) -> list[str]:
    """Each line that only one of the two masked logs holds."""
    return [
        f"log {d[0]} {d[2:]}"
        for d in difflib.ndiff(_log_lines(a), _log_lines(b))
        if d[0] in "+-"
    ]


REORDER: list[re.Pattern] = []
SKIP_DIRS = {"hlo"}
SKIP_FILES = {"out.log", "profile.txt"}


def compare(ref: Path, new: Path) -> list[str]:
    diffs: list[str] = []
    mr = json.loads((ref / "manifest.json").read_text())
    mn = json.loads((new / "manifest.json").read_text())
    for name, info in mr["texts"].items():
        if name not in mn["texts"]:
            diffs.append(f"text {name}: missing")
            continue
        if info["exit"] != mn["texts"][name]["exit"]:
            diffs.append(
                f"text {name}: exit {info['exit']} -> "
                f"{mn['texts'][name]['exit']}"
            )
        a = (ref / "texts" / f"{name}.txt").read_bytes()
        b = (new / "texts" / f"{name}.txt").read_bytes()
        if a != b:
            same_lines = sorted(a.splitlines()) == sorted(b.splitlines())
            if same_lines and any(p.search(name) for p in REORDER):
                diffs.append(f"text {name}: lines reordered (allowed)")
            else:
                diffs.append(f"text {name}: stdout differs")
    for name, info in mr["runs"].items():
        if name not in mn["runs"]:
            diffs.append(f"run {name}: missing")
            continue
        ni = mn["runs"][name]
        if info["exit"] != ni["exit"]:
            diffs.append(f"run {name}: exit {info['exit']} -> {ni['exit']}")
        if info.get("hlo") != ni.get("hlo"):
            ha, hb = info.get("hlo") or {}, ni.get("hlo") or {}
            for mod in sorted(set(ha) | set(hb)):
                if ha.get(mod) != hb.get(mod):
                    diffs.append(f"run {name}: hlo {mod} differs")
        if info.get("analysis") != ni.get("analysis"):
            aa, ab = info.get("analysis"), ni.get("analysis")
            if isinstance(aa, dict) and isinstance(ab, dict):
                for k in sorted(set(aa) | set(ab)):
                    if TOL and all(
                        _HASH.fullmatch(str(v.get(k))) for v in (aa, ab)
                    ):
                        continue
                    if aa.get(k) != ab.get(k):
                        diffs.append(
                            f"run {name}: analysis {k} differs: "
                            f"{str(aa.get(k))[:160]} -> "
                            f"{str(ab.get(k))[:160]}"
                        )
            else:
                diffs.append(f"run {name}: analysis {aa} -> {ab}")
        rdir, ndir = ref / "runs" / name, new / "runs" / name
        if LOGS:
            diffs += [
                f"run {name}: {d}"
                for d in _log_diffs(rdir / "out.log", ndir / "out.log")
            ]
        for f in sorted(rdir.rglob("*")):
            rel = f.relative_to(rdir)
            if f.is_dir() or rel.parts[0] in SKIP_DIRS or f.name in SKIP_FILES:
                continue
            g = ndir / rel
            if not g.exists():
                diffs.append(f"run {name}: {rel} missing")
                continue
            seen = len(WORST)
            diffs += [f"run {name}: {rel}: {d}" for d in cmp_file(f, g)]
            WORST[seen:] = [(r, d, f"{name}: {w}") for r, d, w in WORST[seen:]]
        for g in sorted(ndir.rglob("*")):
            rel = g.relative_to(ndir)
            if g.is_dir() or rel.parts[0] in SKIP_DIRS or g.name in SKIP_FILES:
                continue
            if not (rdir / rel).exists():
                diffs.append(f"run {name}: {rel} new file")
    for kind in ("text", "run"):
        for name in mn[f"{kind}s"]:
            if name not in mr[f"{kind}s"]:
                diffs.append(f"{kind} {name}: new {kind}")
    return diffs


def main() -> int:
    global TOL, LOGS
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("ref", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--allow", action="append", default=[])
    ap.add_argument("--reorder", action="append", default=[])
    ap.add_argument("--only", default=None)
    ap.add_argument("--logs", action="store_true")
    ap.add_argument("--rtol", type=float, default=None, metavar="R")
    ap.add_argument("--atol", type=float, default=0.0, metavar="A")
    a = ap.parse_args()
    if a.rtol is not None:
        TOL = (a.rtol, a.atol)
    elif a.atol:
        ap.error("--atol needs --rtol")
    LOGS = a.logs
    REORDER.extend(re.compile(p) for p in a.reorder)
    allow_reordered = re.compile(r"lines reordered \(allowed\)")
    allow = [re.compile(p) for p in a.allow]
    ROOTS.extend([str(a.ref.resolve()), str(a.new.resolve())])
    diffs = compare(a.ref, a.new)
    only = re.compile(a.only or "")
    names = [
        name
        for capture in (a.ref, a.new)
        for kind, entries in json.loads(
            (capture / "manifest.json").read_text()
        ).items()
        if kind in ("texts", "runs")
        for name in entries
    ]
    if not any(only.search(name) for name in names):
        print("nothing to compare")
        return 1
    if a.only:
        diffs = [
            d
            for d in diffs
            if (m := re.match(r"(?:run|text) ([^:]+):", d))
            and only.search(m.group(1))
        ]
    allow.append(allow_reordered)
    bad = [d for d in diffs if not any(p.search(d) for p in allow)]
    ok = [d for d in diffs if d not in bad]
    for d in ok:
        print(f"ALLOWED  {d}")
    for d in bad:
        print(f"DIFF     {d}")
    if TOL:
        # By size, the last digit of a printed number apart, then by
        # ratio: a ratio near 1 marks a quantity that is round-off.
        exact = [w for w in WORST if not re.search(r"\.(dat|txt) \[", w[2])]
        for title, key, rows in (
            ("largest deviations in stored arrays", 0, exact),
            (
                "largest deviations in texts",
                1,
                [w for w in WORST if w not in exact],
            ),
        ):
            print(f"{title} ({len(rows)} differ):")
            for ratio, dev, where in sorted(rows, key=lambda w: -w[key])[:8]:
                print(f"  {dev:.1e}  {ratio:.1e} of its scale  {where}")
    print(f"{len(bad)} unallowed difference(s), {len(ok)} allowed.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
