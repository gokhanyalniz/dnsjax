"""Character ranges of documentation inside a Python source file.

``doc_ranges(src)`` returns sorted ``(start, end, kind)`` offsets into
*src* for every comment, every docstring (module, class, function) and
every string constant inside a ``description=`` / ``help=`` keyword:
the only text ``oxford.py`` rewrites.
"""

import ast
import io
import sys
import tokenize
from itertools import accumulate
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _tree import docstring_nodes  # noqa: E402


def doc_ranges(src):
    lines = src.split("\n")
    offs = [0, *accumulate(len(line) + 1 for line in lines)]

    def pos(line, col):
        return offs[line - 1] + col

    def span(node):
        """Offsets of a syntax-tree node, whose columns count UTF-8 bytes."""
        return tuple(
            pos(line, len(lines[line - 1].encode()[:col].decode()))
            for line, col in (
                (node.lineno, node.col_offset),
                (node.end_lineno, node.end_col_offset),
            )
        )

    ranges = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            ranges.append((pos(*tok.start), pos(*tok.end), "comment"))
    tree = ast.parse(src)
    ranges += [(*span(d.value), "docstring") for d in docstring_nodes(tree)]
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in (
            "description",
            "help",
        ):
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Constant) and isinstance(
                    sub.value, str
                ):
                    ranges.append((*span(sub), "kwstring"))
    return sorted(ranges)
