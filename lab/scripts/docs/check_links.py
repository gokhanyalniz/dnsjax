"""Check relative links and #anchors in Markdown files (GitHub slugs).

Usage: python check_links.py FILE.md [...]

The exit status is 1 on any broken link, 2 when no file is named.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _tree import slug  # noqa: E402

LINK = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HEAD = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def anchors(path: Path) -> set[str]:
    """The fragments *path* defines: its headings' slugs and HTML anchors."""
    seen: dict[str, int] = {}
    res = set()
    in_code = False
    for line in path.read_text().splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = HEAD.match(line)
        if m:
            s = slug(m.group(2))
            n = seen.get(s, 0)
            res.add(s if n == 0 else f"{s}-{n}")
            seen[s] = n + 1
        # An HTML anchor (``<a id="x">`` / ``<a name="x">``) is a target too.
        res.update(re.findall(r'<a\s+(?:id|name)="([^"]+)"', line))
    return res


def broken(path: Path) -> list[str]:
    """The relative links of *path*, images included, that lead nowhere."""
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
    # A link in a code span is text; a code span in a link's text is not
    # looked at, only the target after it.
    text = re.sub(r"`[^`\n]*`", "", text)
    out = []
    for target in LINK.findall(text):
        if re.match(r"[a-z]+:", target):
            continue
        path_part, _, frag = target.partition("#")
        dest = path.parent / path_part if path_part else path
        if not dest.exists():
            out.append(f"missing path {target}")
        elif frag and dest.suffix == ".md" and frag not in anchors(dest):
            out.append(f"missing anchor {target}")
    return out


def main(names: list[str]) -> int:
    if not names:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    problems = [(n, p) for n in names for p in broken(Path(n))]
    for name, problem in problems:
        print(f"{name}: {problem}")
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
