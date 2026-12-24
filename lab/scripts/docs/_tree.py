"""What the documentation tools share: git, file versions and docstrings.

A git command that fails ends the tool with git's message: a mistyped
ref must not read as "nothing changed".
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

#: The repository holding these tools (``lab/scripts/docs/``).
ROOT = Path(__file__).resolve().parents[3]

#: The syntax-tree nodes that can carry a docstring.
DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def git(root: Path, *args: str) -> str:
    """Stdout of a git command in *root*; exits (status 2) if it fails.

    A file name is printed as it is, not quoted when it is not ASCII.
    """
    command = ["git", "-c", "core.quotePath=false", *args]
    r = subprocess.run(command, cwd=root, capture_output=True)
    if r.returncode:
        message = r.stderr.decode(errors="replace").strip()
        print(f"git {' '.join(args)}: {message}", file=sys.stderr)
        raise SystemExit(2)
    return r.stdout.decode(errors="surrogateescape")


def tracked(root: Path, *patterns: str) -> list[str]:
    """The tracked files (that match *patterns*); exits if there is none."""
    files = git(root, "ls-files", "--", *patterns).splitlines()
    if not files:
        print(f"no tracked file in {root} to read", file=sys.stderr)
        raise SystemExit(2)
    return files


def changed(root: Path, base: str, new: str | None = None) -> list[str]:
    """Files that differ between *base* and *new* (or the working tree).

    A renamed file is one removed and one added, so that neither name
    is left out.
    """
    refs = [base] + ([new] if new else [])
    out = git(root, "diff", "--no-renames", "--name-only", *refs, "--")
    return out.splitlines()


def untracked(root: Path, *patterns: str) -> list[str]:
    """Files git neither tracks nor ignores."""
    return git(
        root, "ls-files", "--others", "--exclude-standard", "--", *patterns
    ).splitlines()


def version(root: Path, ref: str | None, path: str) -> str | None:
    """*path* at *ref* (the working tree when ``None``); ``None`` if absent.

    A byte that is no UTF-8 is kept as a surrogate, so two versions
    compare equal only if their bytes do.
    """
    if ref is None:
        p = root / path
        if not p.is_file():
            return None
        return p.read_bytes().decode(errors="surrogateescape")
    git(root, "rev-parse", "--verify", f"{ref}^{{commit}}")
    r = subprocess.run(
        ["git", "show", f"{ref}:{path}"], cwd=root, capture_output=True
    )
    if r.returncode:
        return None
    return r.stdout.decode(errors="surrogateescape")


def docstring_nodes(tree: ast.AST) -> list[ast.Expr]:
    """The statement of every docstring in *tree*."""
    return [
        node.body[0]
        for node in ast.walk(tree)
        if isinstance(node, DOCUMENTED)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    ]


def slug(text: str) -> str:
    """GitHub's link slug for a heading text."""
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text).strip().lower()
    return "".join(
        "-" if ch == " " else ch
        for ch in text
        if ch in " -_" or unicodedata.category(ch)[0] in "LN"
    )
