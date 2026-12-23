#!/usr/bin/env python3
r"""List definitions no program reaches, and copied blocks of statements.

Usage::

    dead_code.py [--tree DIR] [--only REGEX] [--min-lines N]
                 [--no-clones | --no-dead]

Reads the tracked ``*.py`` files of *DIR* (default: this repository) by
syntax tree, importing nothing, in a few seconds.  Its output is a list
to judge, not a verdict: Python can reach a function in ways no reader
of the source sees.

**Definitions.**  A graph of references is walked from the roots: the
module-level statements of every file outside the test directories, and
the entry points the ``pyproject.toml`` files name.  Nodes are the
module-level functions, classes and constants, and the methods.  A
reference is *resolved* when an import, a module alias or the module's
own scope leads to the definition; so ``f.defvjp(fwd, bwd)`` reaches
``fwd``, and a function called by dead code alone is dead.  An attribute
of an object the source does not identify (``flow_module.step_cnab2``)
and a string (``getattr``) match *by name*.  Three lists come out, each
line ``path:line name lines``:

- ``UNUSED``: reached neither from the programs nor from the tests;
- ``TESTS ONLY``: reached from the tests alone;
- ``BY NAME ONLY``: reached, but no resolved reference leads there, so
  another definition of that name may be the one in use.  A flow module's
  interface is on this list by design.  Methods are left out of it: a
  method is always reached by name.

``[docs: ...]`` marks a name that a tracked document or notebook gives,
which may make it public.  Dunder methods, pydantic's validators and
every method of a class with a base from outside the repository (which
may call it) count as reached with their class; every definition of a
test file counts as reached from the tests.

**Clones.**  Runs of consecutive statements that agree once every
variable name is blanked (attributes, constants and operators are
kept), in two places, over at least ``--min-lines`` lines (default 10),
longest first.  Two runs that differ in one statement in the middle are
reported as two.  Tests are left out.

Exit status: 0; the lists are advice.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
#: Decorators that hand the function to a caller the source never names.
REGISTERING = re.compile(r"validator|serializer|fixture|^register")
IDENT = re.compile(r"[A-Za-z_]\w*(?:[.:][A-Za-z_]\w*)*")

Node = tuple[str, str]  # (module, qualified name); "" is the module body


def module_name(path: str) -> str:
    """Dotted import name of a tracked file; its stem outside a package."""
    for root in ("src/", "lab/src/"):
        if path.startswith(root):
            name = path[len(root) : -3].replace("/", ".")
            return name.removesuffix(".__init__")
    return path[:-3].replace("/", ".")


def is_test(path: str) -> bool:
    return path.startswith(("tests/", "lab/tests/"))


def docstrings(tree: ast.AST) -> set[int]:
    """Ids of the string statements, which refer to nothing."""
    return {
        id(x.value)
        for x in ast.walk(tree)
        if isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant)
    }


class Module:
    """One file: its definitions, its imports and who refers to what."""

    def __init__(self, path: str, source: str) -> None:
        self.path, self.name = path, module_name(path)
        self.tree = ast.parse(source)
        self.package = self.name if path.endswith("__init__.py") else None
        self.defs: dict[str, tuple[int, int, list[ast.AST]]] = {}
        # Every import of a name, a function's own included.
        self.imports: dict[str, set[tuple[str, str | None]]] = defaultdict(set)
        self.body: list[ast.AST] = []
        self.registered: list[str] = []
        self._collect()

    def _collect(self) -> None:
        for x in ast.walk(self.tree):
            if isinstance(x, ast.Import):
                for a in x.names:
                    top = a.name if a.asname else a.name.split(".")[0]
                    self.imports[a.asname or top].add((top, None))
            elif isinstance(x, ast.ImportFrom):
                base = x.module or ""
                if x.level:
                    up = self.name.split(".")
                    drop = x.level - (self.package is not None)
                    up = up[: len(up) - drop]
                    base = ".".join([*up, *([base] if base else [])])
                for a in x.names:
                    self.imports[a.asname or a.name].add((base, a.name))
        self._scope(self.tree.body)

    def _scope(self, statements: list[ast.stmt]) -> None:
        for x in statements:
            if isinstance(x, FUNCS):
                self._function(x, x.name)
            elif isinstance(x, ast.ClassDef):
                own: list[ast.AST] = [*x.decorator_list, *x.bases, *x.keywords]
                foreign = any(self._foreign(b) for b in x.bases)
                for y in x.body:
                    if isinstance(y, FUNCS) and not (
                        foreign
                        or y.name.startswith("__")
                        or self._registers(y)
                    ):
                        self._function(y, f"{x.name}.{y.name}")
                    else:
                        own.append(y)
                self._define(x.name, x, own)
            elif isinstance(x, (ast.If, ast.Try, ast.With)):
                # Conditional definitions; the test is module-level code.
                self.body += [getattr(x, "test", None) or ast.Pass()]
                for part in ("body", "orelse", "finalbody"):
                    self._scope(getattr(x, part, []))
                for h in getattr(x, "handlers", []):
                    self._scope(h.body)
            elif (
                isinstance(x, (ast.Assign, ast.AnnAssign))
                and isinstance(
                    t := (x.targets[0] if hasattr(x, "targets") else x.target),
                    ast.Name,
                )
                and not t.id.startswith("__")
            ):
                self._define(t.id, x, [x.value] if x.value else [])
                # The value is computed at import whatever uses the name.
                self.body += [x.value] if x.value else []
            else:
                self.body.append(x)

    def _foreign(self, base: ast.expr) -> bool:
        """Whether a base class comes from outside the repository."""
        root = base
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        origins = self.imports.get(getattr(root, "id", ""), ())
        return any(not o.startswith("dnsjax") for o, _ in origins)

    def _registers(self, x: ast.AST) -> bool:
        names = [n for d in x.decorator_list for n in ast.walk(d)]
        return any(
            REGISTERING.search(getattr(n, "id", getattr(n, "attr", "")))
            for n in names
        )

    def _function(self, x: ast.AST, qualname: str) -> None:
        # Decorators and defaults run at import; the rest when called.
        self.body += [*x.decorator_list, *x.args.defaults]
        self.body += [d for d in x.args.kw_defaults if d]
        returns = [x.returns] if x.returns else []
        self._define(qualname, x, [*x.body, x.args, *returns])
        if self._registers(x):
            self.registered.append(qualname)

    def _define(self, name: str, x: ast.AST, parts: list[ast.AST]) -> None:
        line, end, old = self.defs.get(name, (x.lineno, x.end_lineno, []))
        self.defs[name] = (line, end, old + parts)


class Graph:
    def __init__(self, modules: list[Module]) -> None:
        self.modules = {m.name: m for m in modules}
        self.stems: dict[str, list[str]] = defaultdict(list)
        self.by_name: dict[str, list[Node]] = defaultdict(list)
        for m in modules:
            self.stems[m.name.rsplit(".", 1)[-1]].append(m.name)
            for q in m.defs:
                self.by_name[q.rsplit(".", 1)[-1]].append((m.name, q))
        self.edges = {
            (m.name, q): self._refs(m, parts)
            for m in modules
            for q, (_, _, parts) in m.defs.items()
        }
        self.bodies = {m.name: self._refs(m, m.body) for m in modules}
        for m in modules:
            self.bodies[m.name][0].update((m.name, q) for q in m.registered)

    def _module(self, name: str) -> list[str]:
        """Tracked modules an import name can mean: a script by its stem."""
        if name in self.modules:
            return [name]
        return [] if "." in name else self.stems.get(name, [])

    def resolve(self, mod: str, name: str, seen=()) -> list[Node | str]:
        """Definitions, or modules (``str``), that *name* means in *mod*."""
        if (mod, name) in seen:
            return []
        m = self.modules[mod]
        if name in m.defs:
            return [(mod, name)]
        out: list[Node | str] = []
        for base, attr in m.imports.get(name, ()):
            if attr is None:
                out += self._module(base)
            elif sub := self._module(f"{base}.{attr}"):
                out += sub
            else:
                for b in self._module(base):
                    out += self.resolve(b, attr, (*seen, (mod, name)))
        if out:
            return out
        if f"{mod}.{name}" in self.modules:
            return [f"{mod}.{name}"]
        return []

    def _value(self, m: Module, x: ast.AST) -> list[Node | str]:
        if isinstance(x, ast.Name):
            return self.resolve(m.name, x.id)
        if isinstance(x, ast.Attribute):
            out: list[Node | str] = []
            for base in self._value(m, x.value):
                if isinstance(base, str):
                    out += self.resolve(base, x.attr)
                elif f"{base[1]}.{x.attr}" in self.modules[base[0]].defs:
                    out.append((base[0], f"{base[1]}.{x.attr}"))
            return out
        return []

    def _refs(self, m: Module, parts) -> tuple[set[Node], set[Node]]:
        """Resolved and by-name references of the syntax trees *parts*."""
        sure: set[Node] = set()
        maybe: set[Node] = set()
        for part in parts:
            docs = docstrings(part)
            for x in ast.walk(part):
                if isinstance(x, (ast.Name, ast.Attribute)):
                    found = self._value(m, x)
                    sure.update(r for r in found if isinstance(r, tuple))
                    if isinstance(x, ast.Attribute) and not found:
                        maybe.update(self.by_name.get(x.attr, ()))
                elif (
                    isinstance(x, ast.Constant)
                    and isinstance(x.value, str)
                    and id(x) not in docs
                    and IDENT.fullmatch(x.value)
                ):
                    last = re.split(r"[.:]", x.value)[-1]
                    maybe.update(self.by_name.get(last, ()))
        return sure, maybe

    def reach(self, start: set[Node]) -> set[Node]:
        seen, todo = set(start), list(start)
        while todo:
            node = todo.pop()
            sure, maybe = self.edges[node]
            for r in (sure | maybe) - seen:
                seen.add(r)
                todo.append(r)
        return seen


def dead(modules: list[Module], tree: Path, files: list[str], only) -> None:
    g = Graph(modules)
    names = {
        n
        for f in files
        if f.endswith(("pyproject.toml", ".yml"))
        for s in IDENT.findall((tree / f).read_text())
        for n in re.split(r"[.:]", s)
    }
    entry = {r for n in names for r in g.by_name.get(n, ())}

    def roots(tests: bool) -> set[Node]:
        found: set[Node] = set()
        for m in modules:
            if is_test(m.path) == tests:
                found |= g.bodies[m.name][0] | g.bodies[m.name][1]
                # A runner finds its test functions at run time.
                found |= {(m.name, q) for q in m.defs} if tests else set()
        return found

    program = g.reach(roots(False) | entry)
    tests = g.reach(roots(True))
    sure = set(entry)
    for m in modules:
        if not is_test(m.path):
            sure |= g.bodies[m.name][0]
    for node in program:
        sure |= g.edges[node][0] - {node}
    documents = {
        f: set(re.findall(r"[A-Za-z_]\w*", (tree / f).read_text()))
        for f in files
        if f.endswith((".md", ".ipynb"))
    }
    lists: dict[str, list[str]] = {
        "UNUSED": [],
        "TESTS ONLY": [],
        "BY NAME ONLY": [],
    }
    for m in modules:
        if is_test(m.path) or not only.search(m.path):
            continue
        for q, (line, end, _) in sorted(m.defs.items(), key=lambda d: d[1][0]):
            node = (m.name, q)
            if node in program:
                if node in sure or "." in q:
                    continue
                kind = "BY NAME ONLY"
            else:
                kind = "TESTS ONLY" if node in tests else "UNUSED"
            last = q.rsplit(".", 1)[-1]
            named = [f for f, words in documents.items() if last in words]
            note = f"  [docs: {', '.join(named[:3])}]" if named else ""
            lists[kind].append(f"  {m.path}:{line} {q} {end - line + 1}{note}")
    for kind, rows in lists.items():
        print(f"{kind}: {len(rows)}", *rows, sep="\n")


class Blank(ast.NodeTransformer):
    """Every variable and argument name to one letter, no annotations."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.Name(id="v", ctx=node.ctx)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        return ast.arg(arg="v", annotation=None)


def blocks(tree: ast.AST):
    """``(function, statements)`` of every statement list in a function."""
    for f in ast.walk(tree):
        if not isinstance(f, FUNCS):
            continue
        todo: list[ast.AST] = [f]
        while todo:
            x = todo.pop()
            for part in ("body", "orelse", "finalbody"):
                body = getattr(x, part, None)
                if isinstance(body, list) and body:
                    yield f.name, body
                    # A nested function is visited as its own.
                    todo += [y for y in body if not isinstance(y, FUNCS)]
            todo += getattr(x, "handlers", [])


def clones(modules: list[Module], min_lines: int, only) -> None:
    runs: list[tuple[str, str, list[tuple[str, int, int]]]] = []
    seeds: dict[tuple, list[tuple[int, int]]] = defaultdict(list)
    for m in modules:
        if is_test(m.path):
            continue
        docs = docstrings(m.tree)
        for name, body in blocks(m.tree):
            row = [
                (
                    ast.dump(Blank().visit(ast.parse(ast.unparse(s)))),
                    s.lineno,
                    s.end_lineno,
                )
                for s in body
                if not (isinstance(s, ast.Expr) and id(s.value) in docs)
            ]
            k = len(runs)
            runs.append((m.path, name, row))
            for i, (text, a, b) in enumerate(row):
                if b - a + 1 >= min_lines:
                    seeds[(text,)].append((k, i))
                if i + 1 < len(row):
                    seeds[(text, row[i + 1][0])].append((k, i))
    found = {}
    for places in seeds.values():
        for p, (k, i) in enumerate(places):
            for h, j in places[p + 1 :]:
                a, b = runs[k][2], runs[h][2]
                if i and j and a[i - 1][0] == b[j - 1][0]:
                    continue  # the run starts earlier
                n = 0
                while (
                    i + n < len(a)
                    and j + n < len(b)
                    and a[i + n][0] == b[j + n][0]
                    and (k != h or i + n < j)
                ):
                    n += 1
                lines = a[i + n - 1][2] - a[i][1] + 1
                if lines >= min_lines:
                    found[(k, i, h, j)] = (lines, n)
    rows = []
    for (k, i, h, j), (lines, n) in found.items():
        (p, f, a), (q, g, b) = runs[k], runs[h]
        if only.search(p) or only.search(q):
            rows.append((lines, n, f"{p}:{a[i][1]} {f}  =  {q}:{b[j][1]} {g}"))
    print(f"CLONES of at least {min_lines} lines: {len(rows)}")
    for lines, n, text in sorted(rows, reverse=True):
        print(f"  {lines} lines, {n} statements: {text}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--tree", type=Path, default=REPO)
    ap.add_argument("--only", type=re.compile, default=re.compile(""))
    ap.add_argument("--min-lines", type=int, default=10)
    ap.add_argument("--no-dead", action="store_true")
    ap.add_argument("--no-clones", action="store_true")
    a = ap.parse_args()
    files = subprocess.run(
        ["git", "-C", a.tree, "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    files = [f for f in files if (a.tree / f).is_file()]
    modules = [
        Module(f, (a.tree / f).read_text()) for f in files if f.endswith(".py")
    ]
    if not a.no_dead:
        dead(modules, a.tree, files, a.only)
    if not a.no_clones:
        clones(modules, a.min_lines, a.only)


if __name__ == "__main__":
    main()
