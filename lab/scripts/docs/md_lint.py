"""Check the Markdown lines a change adds against the prose rules.

Usage::

    uv run python lab/scripts/docs/md_lint.py BASE [NEW] [--root DIR]
        [-- FILE.md ...]

For each FILE (default: every ``.md`` changed between BASE and NEW, NEW
being a git ref or, when omitted, the working tree), the lines present
in NEW and not in BASE, outside code fences, are checked for: a width
over 79 columns (table rows, headings, HTML and lines carrying a URL
or link excepted); a spelling ``oxford.py`` would rewrite; a word of
``banned_words.TONE`` or ``WORDS`` outside a code span; and an odd
number of ``$`` outside code spans, which is inline math broken across a
line (GitHub renders that raw).  The rules of the docs and the checks of
``check_docstrings.py`` / ``lint_docs.py`` for Python prose, applied to
Markdown.  Prints ``path:line: reason``; the exit status is 1 on any
finding, 2 where git cannot read a ref.  *DIR* is the repository to read
(default: the one holding this script).
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _tree import ROOT, changed, version  # noqa: E402
from banned_words import TONE, WORDS  # noqa: E402
from oxford import spelling_changes  # noqa: E402

CODE_SPAN = re.compile(r"`[^`\n]*`")
SKIP_WIDTH = re.compile(r"^\s*(\||#|<)|https?://|\]\(")


def added_lines(old: str, new: str) -> list[tuple[int, str]]:
    """``(line number, text)`` of the NEW lines outside code fences."""
    a, b = old.splitlines(), new.splitlines()
    added = set()
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(
        None, a, b, autojunk=False
    ).get_opcodes():
        if tag in ("replace", "insert"):
            added.update(range(j1, j2))
    out, fence = [], False
    for j, line in enumerate(b):
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if not fence and j in added:
            out.append((j + 1, line))
    return out


def problems(line: str) -> list[str]:
    why = []
    if len(line) > 79 and not SKIP_WIDTH.search(line):
        why.append(f"{len(line)} columns")
    prose = CODE_SPAN.sub(" ", line)
    why += [
        f"spelling {old!r} (write {new!r})"
        for old, new in spelling_changes(prose)
    ]
    banned = {m.group(1) for rx in (TONE, WORDS) for m in rx.finditer(prose)}
    why += [f"banned word {w!r}" for w in sorted(banned)]
    if len(re.findall(r"(?<![\\$])\$(?!\$)", prose)) % 2:
        why.append("inline math broken across a line")
    return why


def main(argv: list[str]) -> int:
    files: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, files = argv[:i], argv[i + 1 :]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base")
    ap.add_argument("new", nargs="?")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    root = a.root.resolve()
    if not files:
        files = [f for f in changed(root, a.base, a.new) if f.endswith(".md")]
    bad = 0
    for path in files:
        old, new = (version(root, ref, path) for ref in (a.base, a.new))
        if old is None and new is None:
            print(f"{path}: in neither version")
            bad += 1
        for n, line in added_lines(old or "", new or ""):
            for why in problems(line):
                print(f"{path}:{n}: {why}")
                bad += 1
    print(f"{bad} finding(s)", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
