#!/usr/bin/env python3
r"""What one compiled program holds at its memory peak, from an XLA dump.

``memory_budget.py`` gives how much: XLA's own buffer assignment of the
step, read through ``memory_analysis()``.  This reads the same buffer
assignment from the dump XLA writes beside it and says what: the
buffers live at the program's maximum, with their shapes, live ranges,
operands, users and the JAX operation that formed them, the live bytes
at each transform batch, and the difference between two dumps of the
same program (two trees, two variants).  It is JAX-free and reads text
only.

Usage (from the repository root)::

    # a dump of one program (memory_budget.py --dump DIR writes one per
    # layout; refactor/capture.py one per run, under runs/<run>/hlo)
    python lab/scripts/performance/memory_peak.py DIR
    # the difference between two trees' dumps of the same program
    python lab/scripts/performance/memory_peak.py DIR_A --diff DIR_B
    # the live set at one index of the schedule, and a JSON summary
    python lab/scripts/performance/memory_peak.py DIR --at 354 \
        --json peak.json

*DIR* is a dump directory, or one module's dump prefix or file.  In a
directory every module whose name matches ``--program`` (a regular
expression, default the time steps
``predict_and_fully_correct|step_cnab2``) is read; ``--diff`` pairs the
modules of the two dumps by program name.  A dump needs the optimized
HLO as text and the buffer assignment, which
``XLA_FLAGS="--xla_dump_to=DIR --xla_dump_hlo_as_text"`` writes for
every compiled module (``--xla_dump_hlo_module_re=REGEX`` keeps the
ones whose name matches).

What it reports, per module:

- **allocated**: the temporaries' allocation (the ``preallocated-temp``
  entries of ``*-buffer-assignment.txt``), which is
  ``memory_analysis().temp_size_in_bytes`` and what the program adds to
  a rank's resident arguments;
- **live maximum**: the largest sum of the sizes of the values live at
  one index of the flattened schedule (``*-live-range.txt``), over all
  buffers (arguments included) and over the temporaries alone.  The
  allocation packs the temporaries' live ranges into one arena and sits
  above their own live maximum;
- **transform batches**: the live bytes at each inverse real FFT and the
  maximum over its batch (from the batch's first FFT to its last), in
  the computation that holds it (the entry, a ``while`` body, a
  ``conditional`` branch), and the buffers of at least
  ``--min-fields`` fields live across the whole batch that are
  ``args-only`` (below);
- **loops**: each ``while`` whose body holds an FFT (a corrector), with
  the arrays its carried tuple holds;
- **at the maximum**: the buffers of at least ``--min-fields`` fields,
  largest first.  ``args-only`` marks one formed from arguments and
  constants alone, which could be formed where it is used.

The unit ``F`` is one spectral field: one component of parameter 0,
the state (its bytes over its leading extent; ``--field-bytes``
overrides it).

The dump's own "Live ranges at N (peak)" is not this maximum: XLA picks
that index by a running sum that still counts the buffers whose range
ended one instruction earlier, so where a large buffer has just died
it lands one instruction late.  This recomputes the sum at every index
from the ranges (inclusive at both ends) and the values' sizes, and
prints XLA's index beside its own.  The live sum counts every value,
so a value that reuses its operand's buffer in place counts twice at
the instruction that forms it.

A tuple-shaped value is its index table, 8 bytes per element; its
elements are values of their own.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

#: Bytes per element of each HLO primitive type.
DTYPE_BYTES = {
    "pred": 1,
    "s4": 1,
    "u4": 1,
    "s8": 1,
    "u8": 1,
    "s16": 2,
    "u16": 2,
    "f16": 2,
    "bf16": 2,
    "s32": 4,
    "u32": 4,
    "f32": 4,
    "s64": 8,
    "u64": 8,
    "f64": 8,
    "c64": 8,
    "c128": 16,
    "token": 0,
}

BA_SUFFIX = "-buffer-assignment.txt"
LR_SUFFIX = "-live-range.txt"


# ── HLO text ─────────────────────────────────────────────────────────


def _matching(text: str, start: int) -> int:
    """Index of the bracket that closes the one at *start*."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    stack = [pairs[text[start]]]
    i = start + 1
    while stack:
        ch = text[i]
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch == stack[-1]:
            stack.pop()
        i += 1
    return i - 1


def _split_top(text: str) -> list[str]:
    """Split on the commas outside every bracket."""
    out, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def shape_bytes(shape: str) -> int:
    """Bytes of an array shape such as ``c128[3,17,7,4]{3,2,1,0}``."""
    m = re.match(r"(\w+)\[([^\]]*)\]", shape.strip())
    if m is None:
        return 0
    n = DTYPE_BYTES.get(m.group(1), 0)
    for d in filter(None, m.group(2).split(",")):
        n *= int(d.lstrip("<="))
    return n


def tuple_elements(shape: str) -> list[str]:
    """The element shapes of a tuple shape, without index comments."""
    inner = re.sub(r"/\*index=\d+\*/", "", shape.strip()[1:-1])
    return _split_top(inner)


@dataclass
class Instr:
    name: str
    shape: str
    opcode: str
    operands: list[str]
    attrs: str
    computation: str
    op_name: str = ""
    #: the text between the opcode's parentheses
    inner: str = ""


@dataclass
class Module:
    """One module's optimized HLO, parsed for names, shapes and calls."""

    instrs: dict[str, Instr] = field(default_factory=dict)
    users: dict[str, list[str]] = field(default_factory=dict)
    #: computation -> (calling instruction, how it calls it)
    caller: dict[str, tuple[str, str]] = field(default_factory=dict)
    entry: str = ""

    def where(self, comp: str) -> str:
        """The chain of calls that leads from the entry to *comp*."""
        parts = []
        while comp in self.caller:
            instr, how = self.caller[comp]
            parts.append(f"{instr} {how}")
            comp = self.instrs[instr].computation
        return " > ".join(reversed(parts)) or "entry"


_INSTR = re.compile(r"^\s+(?:ROOT\s+)?%?([\w.\-]+)\s*=\s*(.*)$")
_HEADER = re.compile(r"^(ENTRY\s+)?%?([\w.\-]+)\s.*\{\s*$")


def parse_hlo(path: Path) -> Module:
    mod = Module()
    comp = ""
    for line in path.read_text().splitlines():
        if not line.startswith(" "):
            h = _HEADER.match(line)
            if h:
                comp = h.group(2)
                if h.group(1):
                    mod.entry = comp
            continue
        m = _INSTR.match(line)
        if m is None:
            continue
        name, rest = m.group(1), m.group(2)
        if rest.startswith("("):
            end = _matching(rest, 0)
            shape, rest = rest[: end + 1], rest[end + 1 :].lstrip()
        else:
            shape, _, rest = rest.partition(" ")
        op = re.match(r"([\w\-]+)\(", rest)
        if op is None:
            continue
        end = _matching(rest, op.end() - 1)
        operands = re.findall(r"%([\w.\-]+)", rest[op.end() : end])
        attrs = rest[end + 1 :]
        meta = re.search(r'op_name="([^"]*)"', attrs)
        mod.instrs[name] = Instr(
            name,
            shape,
            op.group(1),
            operands,
            attrs,
            comp,
            meta.group(1) if meta else "",
            rest[op.end() : end],
        )
    for ins in mod.instrs.values():
        for o in ins.operands:
            mod.users.setdefault(o, []).append(ins.name)
        for key in ("body", "condition", "to_apply"):
            c = re.search(rf"\b{key}=%?([\w.\-]+)", ins.attrs)
            if c and ins.opcode in ("while", "call", "conditional"):
                mod.caller[c.group(1)] = (ins.name, key)
        branches = re.search(r"branch_computations=\{([^}]*)\}", ins.attrs)
        if branches:
            for k, b in enumerate(re.findall(r"%?([\w.\-]+)", branches[1])):
                mod.caller[b] = (ins.name, f"branch {k}")
        for k, key in enumerate(("true_computation", "false_computation")):
            c = re.search(rf"{key}=%?([\w.\-]+)", ins.attrs)
            if c:
                mod.caller[c.group(1)] = (ins.name, f"branch {1 - k}")
    return mod


# ── Buffer assignment and live ranges ─────────────────────────────────


def _key(name: str) -> str:
    """A value's name with its shape index, ``{}`` when it has none."""
    return name if "{" in name else name + "{}"


@dataclass
class Dump:
    path: Path
    program: str
    hlo: Module
    #: value -> (bytes, allocation kind)
    values: dict[str, tuple[int, str]]
    allocated: int
    sequence: list[str]
    ranges: dict[str, tuple[int, int]]
    printed_peak: int | None
    barriers_before: int | None
    field_bytes: int = 0
    field_from: str = ""


def _allocation_kind(header: str) -> str:
    if "preallocated-temp" in header:
        return "temp"
    if "parameter" in header:
        return "arg"
    if "constant" in header:
        return "const"
    if "maybe-live-out" in header:
        return "out"
    if "thread-local" in header:
        return "local"
    return "other"


def _program_name(prefix: Path) -> str:
    """The program a dump prefix names, e.g. ``_step_cnab2``."""
    name = re.sub(r"^module_\d+\.(jit_)?", "", prefix.name)
    return re.sub(r"\.\w*after_optimizations$", "", name)


def read_dump(prefix: Path) -> Dump:
    """Read one module's dump, *prefix* its ``*after_optimizations``."""
    hlo = parse_hlo(Path(str(prefix) + ".txt"))
    values: dict[str, tuple[int, str]] = {}
    allocated = 0
    kind = "other"
    for line in Path(str(prefix) + BA_SUFFIX).read_text().splitlines():
        a = re.match(r"allocation \d+: size (\d+), (.*)$", line)
        if a:
            kind = _allocation_kind(a.group(2))
            if kind == "temp":
                allocated += int(a.group(1))
            continue
        v = re.match(r"\s+value: <\d+ ([^ >]+)[^>]*> \(size=(\d+),", line)
        if v:
            values[_key(v.group(1))] = (int(v.group(2)), kind)
    sequence: list[str] = []
    ranges: dict[str, tuple[int, int]] = {}
    printed = None
    section = ""
    for line in Path(str(prefix) + LR_SUFFIX).read_text().splitlines():
        s = line.strip()
        if s.startswith("InstructionSequence"):
            section = "seq"
            continue
        if s.startswith("BufferLiveRange"):
            section = "ranges"
            continue
        p = re.match(r"Live ranges at (\d+) \(peak\)", s)
        if p:
            printed = int(p.group(1))
            section = ""
            continue
        if section == "seq":
            m = re.match(r"(\d+):(\S+)$", s)
            if m:
                sequence.append(m.group(2))
        elif section == "ranges":
            m = re.match(r"(\S+):(\d+)-(\d+)$", s)
            if m:
                ranges[_key(m.group(1))] = (int(m.group(2)), int(m.group(3)))
    before = prefix.with_name(
        re.sub(
            r"\.\w*after_optimizations$",
            ".before_optimizations.txt",
            prefix.name,
        )
    )
    n_bar = None
    if before.exists():
        n_bar = before.read_text().count(" opt-barrier(")
    return Dump(
        prefix,
        _program_name(prefix),
        hlo,
        values,
        allocated,
        sequence,
        ranges,
        printed,
        n_bar,
    )


def set_field(d: Dump, field_bytes: int | None) -> None:
    """``F``: *field_bytes*, or one component of parameter 0."""
    if field_bytes:
        d.field_bytes, d.field_from = field_bytes, "--field-bytes"
        return
    p0 = next(
        (
            i
            for i in d.hlo.instrs.values()
            if i.computation == d.hlo.entry
            and i.opcode == "parameter"
            and i.inner.strip() == "0"
        ),
        None,
    )
    dims = re.match(r"\w+\[(\d+)", p0.shape) if p0 else None
    if p0 is None or dims is None:
        raise SystemExit(f"{d.path}: no array parameter 0; --field-bytes")
    d.field_bytes = shape_bytes(p0.shape) // int(dims.group(1))
    d.field_from = f"{p0.name} {re.sub(r'\{.*', '', p0.shape)}"


# ── The live sums ─────────────────────────────────────────────────────


def live_sums(d: Dump) -> tuple[list[int], list[int], list[str]]:
    """Bytes live at each index: all values, the temporaries alone."""
    # A value live out of the program ends past the last instruction.
    n = max([len(d.sequence)] + [e + 1 for _, e in d.ranges.values()])
    total = [0] * (n + 1)
    temp = [0] * (n + 1)
    missing = []
    for name, (s, e) in d.ranges.items():
        if name not in d.values:
            missing.append(name)
            continue
        size, kind = d.values[name]
        total[s] += size
        total[e + 1] -= size
        if kind == "temp":
            temp[s] += size
            temp[e + 1] -= size
    for arr in (total, temp):
        for i in range(1, n + 1):
            arr[i] += arr[i - 1]
    return total[:n], temp[:n], missing


def live_at(d: Dump, i: int) -> list[tuple[str, int, str]]:
    out = []
    for name, (s, e) in d.ranges.items():
        if s <= i <= e and name in d.values:
            size, kind = d.values[name]
            out.append((name, size, kind))
    return sorted(out, key=lambda t: -t[1])


@dataclass
class Batch:
    where: str
    irfft: int
    first: int
    last: int


def batches(d: Dump) -> list[Batch]:
    """FFT batches: the inverse FFTs then the forward ones, per computation.

    An inverse FFT that follows a forward one in the same computation
    opens a new batch.
    """
    out: list[Batch] = []
    open_: dict[str, Batch] = {}
    seen_forward: dict[str, bool] = {}
    for i, name in enumerate(d.sequence):
        ins = d.hlo.instrs.get(name)
        if ins is None or ins.opcode != "fft":
            continue
        kind = re.search(r"fft_type=(\w+)", ins.attrs)
        kind = kind.group(1) if kind else ""
        comp = ins.computation
        inverse = kind in ("IFFT", "IRFFT")
        b = open_.get(comp)
        if b is None or (inverse and seen_forward.get(comp)):
            b = Batch(d.hlo.where(comp), -1, i, i)
            out.append(b)
            open_[comp] = b
            seen_forward[comp] = False
        b.last = i
        if kind == "IRFFT" and b.irfft < 0:
            b.irfft = i
        if not inverse:
            seen_forward[comp] = True
    return out


def _contains_fft(mod: Module, comp: str) -> bool:
    """Whether *comp*, or a computation it calls, holds an FFT."""
    by_comp: dict[str, list[Instr]] = {}
    for ins in mod.instrs.values():
        by_comp.setdefault(ins.computation, []).append(ins)
    callees: dict[str, list[str]] = {}
    for c, (ins, _) in mod.caller.items():
        callees.setdefault(mod.instrs[ins].computation, []).append(c)
    todo, seen = [comp], set()
    while todo:
        c = todo.pop()
        if c in seen:
            continue
        seen.add(c)
        if any(i.opcode == "fft" for i in by_comp.get(c, [])):
            return True
        todo.extend(callees.get(c, []))
    return False


def loops(d: Dump) -> list[dict]:
    out = []
    for ins in d.hlo.instrs.values():
        if ins.opcode != "while":
            continue
        body = re.search(r"\bbody=%?([\w.\-]+)", ins.attrs)
        if body is None or not _contains_fft(d.hlo, body.group(1)):
            continue
        sizes = [shape_bytes(s) for s in tuple_elements(ins.shape)]
        fb = d.field_bytes
        out.append(
            {
                "while": ins.name,
                "where": d.hlo.where(ins.computation),
                "elements": len(sizes),
                "one_field": sum(1 for s in sizes if s == fb),
                "at_least_one_field": sum(1 for s in sizes if s >= fb),
                "fields": sum(sizes) / fb,
            }
        )
    return out


def _arg(name: str) -> str:
    """``args_1__11__1_.1`` as ``args[1][11][1]``."""
    m = re.match(r"args((?:_\d+_)+)_?\.\d+$", name)
    if not m:
        return name
    return "args" + "".join(f"[{k}]" for k in re.findall(r"\d+", m.group(1)))


def describe(d: Dump, value: str) -> dict:
    name = value.split("{")[0]
    ins = d.hlo.instrs.get(name)
    s, e = d.ranges[value]
    size, kind = d.values[value]
    ops = ins.operands if ins else []
    leaf = {"parameter", "constant"}
    args_only = bool(ops) and all(
        d.hlo.instrs[o].opcode in leaf for o in ops if o in d.hlo.instrs
    )
    return {
        "value": value,
        "fields": size / d.field_bytes,
        "bytes": size,
        "alloc": kind,
        "shape": re.sub(r"\{[\d,]*\}", "", ins.shape) if ins else "",
        "range": [s, e],
        "op_name": ins.op_name if ins else "",
        "operands": [_arg(o) for o in ops],
        "users": sorted(set(d.hlo.users.get(name, []))),
        "args_only": args_only and ins is not None and ins.opcode not in leaf,
    }


def summary(d: Dump, min_fields: float) -> dict:
    total, temp, missing = live_sums(d)
    imax = max(range(len(total)), key=total.__getitem__)
    tmax = max(range(len(temp)), key=temp.__getitem__)
    fb = d.field_bytes
    rows = []
    for b in batches(d):
        at = b.irfft if b.irfft >= 0 else b.first
        wmax = max(range(b.first, b.last + 1), key=total.__getitem__)
        across = [
            describe(d, v)
            for v, (s0, e0) in d.ranges.items()
            if s0 < b.first
            and e0 > b.last
            and v in d.values
            and d.values[v][0] >= min_fields * fb
        ]
        rows.append(
            {
                "where": b.where,
                "irfft": at,
                "live": total[at] / fb,
                "live_temp": temp[at] / fb,
                "window": [b.first, b.last],
                "window_max": total[wmax] / fb,
                "window_max_at": wmax,
                "args_only_across": [
                    (x["value"], x["fields"]) for x in across if x["args_only"]
                ],
            }
        )
    at_max = [
        describe(d, v)
        for v, size, _ in live_at(d, imax)
        if size >= min_fields * fb
    ]
    return {
        "program": d.program,
        "dump": str(d.path),
        "field_bytes": fb,
        "field_from": d.field_from,
        "allocated_bytes": d.allocated,
        "allocated": d.allocated / fb,
        "live_max": total[imax] / fb,
        "live_max_at": imax,
        "live_max_where": d.hlo.where(
            d.hlo.instrs[d.sequence[imax]].computation
        )
        if d.sequence[imax] in d.hlo.instrs
        else "",
        "live_max_instr": d.sequence[imax],
        "temp_live_max": temp[tmax] / fb,
        "temp_live_max_at": tmax,
        "printed_peak": d.printed_peak,
        "printed_peak_live": (
            total[d.printed_peak] / fb if d.printed_peak is not None else None
        ),
        "barriers_before": d.barriers_before,
        "barriers_after": sum(
            1 for i in d.hlo.instrs.values() if i.opcode == "opt-barrier"
        ),
        "batches": rows,
        "loops": loops(d),
        "at_max": at_max,
        "unsized_values": len(missing),
    }


# ── Output ────────────────────────────────────────────────────────────


def _print(s: dict) -> None:
    print(f"{s['program']}  ({s['dump']})")
    print(f"  F = {s['field_bytes']} B, one component of {s['field_from']}")
    print(
        f"  allocated temporaries   {s['allocated']:8.2f} F"
        f"  ({s['allocated_bytes']} B)"
    )
    print(
        f"  live maximum, all       {s['live_max']:8.2f} F  at "
        f"{s['live_max_at']} ({s['live_max_instr']}, "
        f"{s['live_max_where']}); XLA's printed peak index "
        f"{s['printed_peak']}: {s['printed_peak_live'] or 0:.2f} F"
    )
    print(
        f"  live maximum, temps     {s['temp_live_max']:8.2f} F  at "
        f"{s['temp_live_max_at']}"
    )
    print(
        f"  opt-barrier: {s['barriers_before']} before optimization, "
        f"{s['barriers_after']} after"
    )
    if s["unsized_values"]:
        print(f"  ({s['unsized_values']} live values without a size)")
    print("  transform batches (live F at the inverse real FFT; batch max):")
    for k, b in enumerate(s["batches"], 1):
        print(
            f"    {k:2d}  at {b['irfft']:5d} {b['live']:8.2f} "
            f"(temps {b['live_temp']:7.2f})  max {b['window_max']:8.2f} at "
            f"{b['window_max_at']} [{b['window'][0]}-{b['window'][1]}]  "
            f"{b['where']}"
        )
        if b["args_only_across"]:
            names = ", ".join(
                f"{v} {f:.2f} F" for v, f in b["args_only_across"]
            )
            print(f"        args-only across it: {names}")
    for lp in s["loops"]:
        print(
            f"  loop {lp['while']} ({lp['where']}): carries "
            f"{lp['elements']} arrays, {lp['one_field']} of one field, "
            f"{lp['at_least_one_field']} of one or more, "
            f"{lp['fields']:.2f} F in all"
        )
    print(f"  at the maximum ({s['live_max_at']}), largest first:")
    for b in s["at_max"]:
        flag = "  args-only" if b["args_only"] else ""
        print(
            f"    {b['fields']:7.2f} F {b['alloc']:5s} {b['value']:40s} "
            f"{b['shape']:24s} {b['range'][0]}-{b['range'][1]}{flag}"
        )
        if b["op_name"]:
            print(f"              {b['op_name']}")
        if b["operands"]:
            print(f"              operands: {', '.join(b['operands'][:12])}")
        if b["users"]:
            more = "" if len(b["users"]) <= 8 else f" (+{len(b['users']) - 8})"
            print(f"              users: {', '.join(b['users'][:8])}{more}")


def _signature(b: dict) -> tuple[str, str]:
    return (b["shape"], re.sub(r"\.\d+", "", b["op_name"]))


def _print_diff(a: dict, b: dict) -> None:
    def row(label: str, x: float, y: float) -> None:
        print(f"  {label:24s} {x:9.2f} {y:9.2f} {y - x:+9.2f}")

    print(f"{a['program']}: A -> B, in F of A ({a['field_bytes']} B)")
    if a["field_bytes"] != b["field_bytes"]:
        print(f"  (B's F is {b['field_bytes']} B: the two differ in size)")
    print(f"  {'':24s} {'A':>9s} {'B':>9s} {'B - A':>9s}")
    row("allocated temporaries", a["allocated"], b["allocated"])
    row("live maximum, all", a["live_max"], b["live_max"])
    row("live maximum, temps", a["temp_live_max"], b["temp_live_max"])
    for k in range(max(len(a["batches"]), len(b["batches"]))):
        ba = a["batches"][k] if k < len(a["batches"]) else None
        bb = b["batches"][k] if k < len(b["batches"]) else None
        if ba and bb:
            row(f"batch {k + 1} at the irfft", ba["live"], bb["live"])
            row(f"batch {k + 1} max", ba["window_max"], bb["window_max"])
        else:
            print(f"  batch {k + 1}: in {'A' if ba else 'B'} only")
    for k in range(max(len(a["loops"]), len(b["loops"]))):
        la = a["loops"][k] if k < len(a["loops"]) else None
        lb = b["loops"][k] if k < len(b["loops"]) else None
        if la and lb:
            print(
                f"  loop {k + 1} carries     {la['elements']:>9d} "
                f"{lb['elements']:>9d}   ({la['one_field']} -> "
                f"{lb['one_field']} of one field)"
            )
    sa = [_signature(x) for x in a["at_max"]]
    sb = [_signature(x) for x in b["at_max"]]
    only_b = [x for x in b["at_max"] if _signature(x) not in sa]
    only_a = [x for x in a["at_max"] if _signature(x) not in sb]
    for label, lst in (("only in B", only_b), ("only in A", only_a)):
        if lst:
            print(f"  at the maximum, {label} (by shape and JAX operation):")
            for x in lst:
                print(
                    f"    {x['fields']:7.2f} F {x['value']:40s} {x['shape']}"
                    f" {x['range'][0]}-{x['range'][1]}"
                )
                if x["op_name"]:
                    print(f"              {x['op_name']}")


# ── Locating modules ──────────────────────────────────────────────────


def modules(path: Path, program: str) -> dict[str, Path]:
    """``{program name: dump prefix}`` of the matching modules."""
    if path.is_dir():
        files = sorted(path.glob("*after_optimizations" + BA_SUFFIX))
    else:
        files = [
            Path(
                str(path).split("after_optimizations")[0]
                + "after_optimizations"
                + BA_SUFFIX
            )
        ]
    out: dict[str, Path] = {}
    for f in files:
        prefix = Path(str(f)[: -len(BA_SUFFIX)])
        name = _program_name(prefix)
        if path.is_dir() and not re.search(program, name):
            continue
        if name in out:
            name = f"{name}#{prefix.name.split('.')[0]}"
        out[name] = prefix
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("dump", type=Path, help="dump directory or module prefix")
    ap.add_argument("--diff", type=Path, default=None, help="a second dump")
    ap.add_argument(
        "--program",
        default=r"^(predict_and_fully_correct|step_cnab2)",
        help="regular expression on the module's program name",
    )
    ap.add_argument("--field-bytes", type=int, default=None)
    ap.add_argument("--min-fields", type=float, default=0.5)
    ap.add_argument("--at", type=int, default=None, help="list one index")
    ap.add_argument("--json", type=Path, default=None, help="write a summary")
    args = ap.parse_args()

    mods = modules(args.dump, args.program)
    if not mods:
        print(f"no module matching {args.program!r} in {args.dump}")
        return 1
    results = {}
    for name, prefix in mods.items():
        d = read_dump(prefix)
        set_field(d, args.field_bytes)
        s = summary(d, args.min_fields)
        results[name] = s
        _print(s)
        if args.at is not None and not 0 <= args.at < len(d.sequence):
            ap.error(f"--at {args.at}: {name} has {len(d.sequence)} indices")
        if args.at is not None:
            total, temp, _ = live_sums(d)
            print(
                f"  live at {args.at} ({d.sequence[args.at]}): "
                f"{total[args.at] / d.field_bytes:.2f} F, temps "
                f"{temp[args.at] / d.field_bytes:.2f} F"
            )
            for v, size, _ in live_at(d, args.at):
                if size >= args.min_fields * d.field_bytes:
                    x = describe(d, v)
                    print(
                        f"    {x['fields']:7.2f} F {x['alloc']:5s} "
                        f"{x['value']:40s} {x['range'][0]}-{x['range'][1]}"
                    )
        print()
    if args.diff is not None:
        other = modules(args.diff, args.program)
        for name, s in results.items():
            if name not in other:
                print(f"{name}: not in {args.diff}")
                continue
            d = read_dump(other[name])
            set_field(d, args.field_bytes)
            sb = summary(d, args.min_fields)
            _print_diff(s, sb)
            print()
    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
