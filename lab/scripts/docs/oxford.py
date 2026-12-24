"""Apply Oxford spelling inside documentation ranges of the Python tree.

Usage: python oxford.py [--dry]

-ise/-isation -> -ize/-ization (the words of `EXEMPT` keep -ise),
modeling -> modelling, artifact -> artefact.  Only comments, docstrings
and description=/help= strings change (see doc_ranges.py), and of those
neither a code span, which names code, nor a URL.  Prints a count per
file; ``--dry`` prints each planned replacement and writes nothing.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _tree import ROOT, tracked  # noqa: E402
from doc_ranges import doc_ranges  # noqa: E402

SUFFIXES = "ations|ation|ers|er|ing|es|ed|e|able"
PAT = re.compile(rf"\b([A-Za-z]+)is({SUFFIXES})\b")
#: What stands before "is" in the words whose -is- is no suffix.
EXEMPT = re.compile(
    r"(?i)(?:un|re|dis|en|mis)?"
    r"(?:\w*w|(?:un|de)?(?:no|ra)|ar|(?:up|sun)?r|adv|advert|appra|appr|"
    r"bra|bru|cha|chast|circumc|compr|comprom|conc|(?:im)?prec|cr|cru|d|"
    r"dem|desp|dev|disgu|enterpr|exc|exerc|expert|(?:en)?franch|gu|improv|inc|"
    r"ka|kle|lia|m|mala|merchand|(?:counter|equi)?po|parad|pr|pra|pract|"
    r"prem|prom|repr|rev|superv|surm|surpr|telev|torto|treat|turquo|v|val)"
)
OTHER = {
    "modeling": "modelling",
    "modeled": "modelled",
    "artifact": "artefact",
    "artifacts": "artefacts",
}
_OTHER = re.compile(rf"\b({'|'.join(OTHER)})\b", re.I)
#: Text that names something and keeps its spelling.
NAMES = re.compile(r"``[^`]+``|`[^`]+`|https?://\S+")


def _new_spelling(m: re.Match) -> str:
    word = m.group(0)
    if new := OTHER.get(word.lower()):
        if word.isupper():
            return new.upper()
        return new.capitalize() if word[0].isupper() else new
    stem, suffix = m.group(1), m.group(2)
    return word if EXEMPT.fullmatch(stem) else f"{stem}iz{suffix}"


def oxford(text: str) -> tuple[str, list[tuple[str, str]]]:
    """*text* in Oxford spelling, and the ``(old, new)`` words changed."""
    done: list[tuple[str, str]] = []

    def replace(m: re.Match) -> str:
        new = _new_spelling(m)
        if new != m.group(0):
            done.append((m.group(0), new))
        return new

    out, last = [], 0
    for name in [*NAMES.finditer(text), None]:
        prose = text[last : name.start() if name else len(text)]
        out.append(_OTHER.sub(replace, PAT.sub(replace, prose)))
        if name:
            out.append(name.group(0))
            last = name.end()
    return "".join(out), done


def spelling_changes(text: str) -> list[tuple[str, str]]:
    """The ``(old, new)`` words :func:`oxford` would change in *text*."""
    return oxford(text)[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry", action="store_true")
    dry = ap.parse_args().dry
    total = 0
    for f in tracked(ROOT, "*.py"):
        path = ROOT / f
        # This script names the spellings it replaces.
        if path == Path(__file__).resolve():
            continue
        src = path.read_text()
        out, last, done = [], 0, []
        for a, b, _kind in doc_ranges(src):
            if a < last:
                continue  # nested range already handled
            text, words = oxford(src[a:b])
            out += [src[last:a], text]
            done += words
            last = b
        if not done:
            continue
        total += len(done)
        print(f"{len(done):4d} {f}")
        if dry:
            for old, new in done:
                print(f"     {old} -> {new}")
        else:
            path.write_text("".join(out) + src[last:])
    print("total", total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
