r"""The repository's own tools refuse what they are there to refuse.

Runs the command-line tools of ``lab/scripts/docs/``, ``refactor/`` and
``release/`` on small inputs written for the purpose, most of them in a
throwaway git repository that holds a copy of the tools, and checks the
exit status and the reported line on a sound input and on one with each
kind of fault:

1. **Changes** (``prose_only``, ``md_lint``): a change of
   prose passes; code, a new, renamed or untracked file, a directive
   comment, TOML data and a ``--help`` string do not; a ref that git
   cannot read is an error in every tool that takes one.
2. **Reports on a change** (``prose_atoms``, ``doc_pointers``): what a
   file loses is listed, also when the file is renamed.
3. **The tree** (``check_refs``, ``check_snake``, ``check_returns``,
   ``check_docstrings``, ``dup_prose``, ``check_links``,
   ``check_imports``, ``dead_code``, ``prose_scan``): each planted
   fault is found and nothing else.
4. **Rewriting** (``oxford``): the words that keep their ``-is-``, code
   spans, URLs and the code after a docstring with wide characters stay;
   ``--dry`` and ``--help`` write nothing; a second run changes nothing.
5. **``check_commit_message``** and ``parse_cmds``: one bad message, or
   command line, per rule.
6. **``compare``** on two synthetic captures: exact, within a tolerance,
   beyond it, a missing, new or renamed part, and nothing to compare.
7. **Releases** (``prepare_release files``, ``pypi_readme``): a file in
   one artefact alone, and LaTeX without a plain form.

8. **``analysis_fp compare``**: equal fingerprints, and a value, a type,
   an array or a schema that differs.

Not covered: ``capture.py``, ``verify.py`` and ``mutate.py`` as a whole
(each installs worktrees), ``ci_job.py``, what asks the network
(``check_render.py``, ``crossref.py``), ``analysis_fp run`` and
``refingerprint.py`` (they need a capture), ``check_extras.py`` (CI's
lint job runs it), and ``doc_inventory.py``, ``lint_docs.py`` and
``reflow.py``.

Usage::

    uv run python lab/tests/test_repo_tools.py
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(line_buffering=True)

REPO = Path(__file__).resolve().parents[2]
DOCS, REFACTOR = "lab/scripts/docs", "lab/scripts/refactor"
RELEASE = "lab/scripts/release"
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
ENV |= {"NO_COLOR": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def run(cwd: Path, tool: str, *args, status: int = 0) -> str:
    """Everything *tool* prints, once its exit status is *status*."""
    r = subprocess.run(
        [sys.executable, cwd / tool, *map(str, args)],
        cwd=cwd,
        env=ENV,
        capture_output=True,
        text=True,
    )
    out = r.stdout + r.stderr
    assert r.returncode == status, (
        f"{tool} {args}: exit {r.returncode}, not {status}\n{out}"
    )
    assert "Traceback" not in out, out
    return out


def git(tree: Path, *args: str) -> None:
    who = ["-c", "user.name=tester", "-c", "user.email=none"]
    subprocess.run(
        ["git", *who, *args], cwd=tree, env=ENV, check=True, stdout=-3
    )


class Tree:
    """A throwaway repository with the tools and *files*, one commit."""

    def __init__(self, files: dict[str, str]) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="dnsjax-tools-")
        self.root = Path(self._tmp.name).resolve()
        for part in (DOCS, REFACTOR):
            shutil.copytree(
                REPO / part,
                self.root / part,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        self.write(files)
        git(self.root, "init", "-q")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-qm", "base")

    def write(self, files: dict[str, str]) -> None:
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def reset(self) -> None:
        git(self.root, "reset", "-q", "--hard")
        git(self.root, "clean", "-qfd")

    def __enter__(self) -> Tree:
        return self

    def __exit__(self, *exc) -> None:
        self._tmp.cleanup()


CODE = '''"""One module."""

import argparse


def area(r):
    """The area of a disc of radius r."""
    return 3 * r * r  # noqa: E501


ap = argparse.ArgumentParser()
ap.add_argument("--r", help="the radius")
'''


def test_change_checks() -> None:
    files = {"a.py": CODE, "b.toml": "x = 1  # one\n", "c.md": "# T\n\nold\n"}
    files["d.yml"] = "# why\nkey: 1\n"
    tool = f"{DOCS}/prose_only.py"
    with Tree(files) as t:

        def check(change: dict, status: int, *options: str) -> str:
            t.write(change)
            out = run(t.root, tool, "HEAD", *options, status=status)
            t.reset()
            return out

        prose = CODE.replace("The area of a", "Area of the")
        assert "OK" in check({"a.py": prose, "c.md": "# T\n\nnew\n"}, 0)
        assert "DIFF" in check({"a.py": CODE.replace("3 *", "4 *")}, 1)
        # What the syntax tree alone does not show, and what --help prints.
        out = check({"a.py": CODE.replace("  # noqa: E501", "")}, 1)
        assert "directive comments changed" in out, out
        out = check({"a.py": CODE.replace("the radius", "R")}, 1)
        assert "strings changed" in out, out
        # Type hints pass where the caller says so, and nothing with them.
        hints = CODE.replace("def area(r):", "def area(r: float) -> float:")
        allow = ("--allow-annotations", "a.py")
        check({"a.py": hints}, 1)
        check({"a.py": hints}, 0, *allow)
        check({"a.py": hints.replace("3 *", "4 *")}, 1, *allow)
        check({"a.py": hints.replace("(r:", "(q:")}, 1, *allow)
        # No other version to compare with.
        assert "NEW! new.py" in check({"new.py": "x = 1\n"}, 1)
        git(t.root, "mv", "a.py", "z.py")
        out = check({"z.py": CODE.replace("3 *", "4 *")}, 1)
        assert "GONE a.py" in out and "NEW! z.py" in out, out
        check({"b.toml": "x = 1  # the first\n"}, 0)
        check({"b.toml": "x = 2  # one\n"}, 1)
        check({"d.yml": "# because\nkey: 1\n"}, 0)
        check({"d.yml": "# why\nkey: 2\n"}, 1)
        t.write({"n.bin": ""})
        (t.root / "n.bin").write_bytes(b"\xff\xfe\x00")
        assert "NEW! n.bin" in run(t.root, tool, "HEAD", status=1)
        # A name that git would quote.
        t.reset()
        t.write({"é.py": CODE})
        git(t.root, "add", "-A")
        git(t.root, "commit", "-qm", "accent")
        out = check({"é.py": CODE.replace("3 *", "4 *")}, 1)
        assert "DIFF é.py" in out, out
        for name in ("prose_only", *REPORTS):
            out = run(t.root, f"{DOCS}/{name}.py", "nosuchref", status=2)
            assert "nosuchref" in out, (name, out)
    print("prose_only: OK")


REPORTS = ("prose_atoms", "doc_pointers", "md_lint")


def test_change_reports() -> None:
    old = "# Title\n\n**A bold claim here.** It holds only for 42 modes.\n"
    new = "# Title\n\nIt holds for all modes, as the next line says too.\n"
    files = {"a.md": old, "b.md": 'See "A bold claim here" in a.md.\n'}
    with Tree(files) as t:
        for name in ("a.md", "moved.md"):
            if name != "a.md":
                git(t.root, "mv", "a.md", name)
            t.write({name: new})
            out = run(t.root, f"{DOCS}/prose_atoms.py", "HEAD")
            assert "42 modes  [GONE]" in out and "only" in out, out
            out = run(t.root, f"{DOCS}/doc_pointers.py", "HEAD")
            assert "REFERENCED" in out and "b.md:1" in out, out
            t.reset()
        lint = f"{DOCS}/md_lint.py"
        t.write({"b.md": files["b.md"] + "A plain line, `artifact` too.\n"})
        run(t.root, lint, "HEAD")
        for line, why in (
            ("word " * 20, "columns"),
            ("to realise it", "'realize'"),
            ("an artifact", "'artefact'"),
            ("it is robust", "banned word 'robust'"),
            ("half of $x +", "inline math"),
        ):
            t.write({"b.md": files["b.md"] + line + "\n"})
            assert why in run(t.root, lint, "HEAD", status=1), line
        run(t.root, lint, "HEAD", "--", "missing.md", status=1)
    print("prose_atoms, doc_pointers, md_lint: OK")


#: One fault of each kind, by the file that carries it.
FAULTS = {
    "src/dnsjax/__init__.py": '"""The package."""\n',
    "src/dnsjax/fine.py": '''"""A module; :func:`~dnsjax.fine.used` is real."""

from dnsjax.gone import x
from dnsjax.prose import absent


def used():
    """Calls ``dnsjax.fine.missing`` and names ``stale_name``."""
    return f"the twin of {x}"


def unused():
    """Returns ``(a, b)``.

    Parameters
    ----------
    q:
        Not in the signature.
    """
    return 1, 2, 3


print(used(), absent)
''',
    "src/dnsjax/prose.py": '''"""The the doubled word.

A paragraph that two modules of this tree carry in the very same words,
long enough to share eight runs of eight words each with its copy.
"""
''',
    "src/dnsjax/more.py": '''"""Another.

A paragraph that two modules of this tree carry in the very same words,
long enough to share eight runs of eight words each with its copy.
"""
''',
}


def test_tree_checks() -> None:
    # The index of check_refs needs the parameter classes it reads.
    params = {}
    for f in (
        "src/dnsjax/parameters.py",
        "src/dnsjax/analysis/transient_growth.py",
        "lab/src/dnsjax_lab/parameters.py",
        "lab/src/dnsjax_lab/extensions/__init__.py",
        "lab/src/dnsjax_lab/twin/driver.py",
        "lab/scripts/twin_postprocess.py",
        "lab/scripts/random_ic_calibrate.py",
        "scripts/snapshot_perturb.py",
    ):
        params[f] = (REPO / f).read_text()
    with Tree(FAULTS | params) as t:

        def hits(tool: str, *args, status: int = 0) -> list[str]:
            out = run(t.root, tool, *args, status=status)
            files = ("fine.py", "prose.py", "more.py")
            return [
                ln for ln in out.splitlines() if any(f in ln for f in files)
            ]

        refs = hits(f"{DOCS}/check_refs.py")
        assert len(refs) == 1 and "dnsjax.fine.missing" in refs[0], refs
        snake = hits(f"{DOCS}/check_snake.py")
        assert len(snake) == 1 and "stale_name" in snake[0], snake
        returns = hits(f"{DOCS}/check_returns.py")
        assert len(returns) == 2, returns
        assert "2-tuple" in returns[0] and "'q' not in" in returns[1]
        prose = run(t.root, f"{DOCS}/check_docstrings.py")
        assert "'src/dnsjax/prose.py', 1, '\"\"\"The the" in prose, prose
        pairs = hits(f"{DOCS}/dup_prose.py")
        assert len(pairs) == 1 and "more.py" in pairs[0], pairs
        imports = hits(f"{REFACTOR}/check_imports.py", status=1)
        assert len(imports) == 2, imports
        assert "dnsjax.gone" in imports[0] and "no absent" in imports[1]
        dead = hits(f"{REFACTOR}/dead_code.py", "--no-clones")
        assert [ln.split()[1] for ln in dead if "fine.py" in ln] == ["unused"]
        lab = run(t.root, f"{REFACTOR}/prose_scan.py", "src")
        assert "the twin of" in lab, lab  # the text of an f-string
    print("the checks of the tree: OK")


def test_links() -> None:
    good = (
        "# A `b` c\n\n[x](#a-b-c) [y](sub/o.md#t-1) [z](https://a.org/n)\n"
        '![i](i.svg) `[not](a-link)` [![i](i.svg)](sub/o.md)\n\n<a id="k">\n'
        "[k](#k)\n\n```\n# no heading\n[no](link)\n```\n"
    )
    with Tree(
        {"g.md": good, "sub/o.md": "# T\n\n# T\n", "i.svg": "<svg/>"}
    ) as t:
        links = f"{DOCS}/check_links.py"
        run(t.root, links, "g.md", "sub/o.md")
        run(t.root, links, status=2)
        for bad in (
            "[x](gone.md)",
            "[x](#a-b)",
            "[x](sub/o.md#t-2)",
            "![x](gone.svg)",
            "[![i](i.svg)](gone.md)",
            "[x](#no-heading)",
        ):
            t.write({"g.md": good + bad + "\n"})
            out = run(t.root, links, "g.md", status=1)
            assert "1 problem(s)" in out, (bad, out)
    print("check_links: OK")


def test_oxford() -> None:
    source = '''def f():
    """μμμμμμμμμμμμ — ä."""
    realise = 1
    return realise


def g(a):
    """Realise, parallelisation of an artifact; see `the artifact`, ``realise``
    and https://a.org/organisation."""
    # Disable the raised noise: otherwise two crises, a promising exercise.
    return help(a, help="modeling, Modeled")
'''
    want = (
        source.replace("Realise, parallelis", "Realize, paralleliz")
        .replace("of an artifact;", "of an artefact;")
        .replace("modeling, Modeled", "modelling, Modelled")
    )
    tool = f"{DOCS}/oxford.py"
    with Tree({"a.py": source}) as t:
        path = t.root / "a.py"
        out = run(t.root, tool, "--dry")
        assert "total 5" in out and "Realise -> Realize" in out, out
        run(t.root, tool, "--help")
        run(t.root, tool, "--dryrun", status=2)
        assert path.read_text() == source
        run(t.root, tool)
        assert path.read_text() == want, path.read_text()
        assert "total 0" in run(t.root, tool)
    sys.path.insert(0, str(REPO / DOCS))
    from oxford import oxford as spell

    kept = (
        "unsurprising unsupervised uncompromising reraises practised prise "
        "disenfranchised imprecise undisguised Kaiser"
    )
    assert spell(kept) == (kept, []), spell(kept)[1]
    assert spell("ARTIFACT re-organised")[0] == "ARTEFACT re-organized"
    print("oxford: OK")


def test_commit_message() -> None:
    tool = f"{DOCS}/check_commit_message.py"
    good = "Solve the wall problem in place\n\nThe `robust` name is code.\n"
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "message"

        def check(message: str, status: int) -> str:
            path.write_text(message)
            return run(REPO, tool, path, status=status)

        check(good, 0)
        check(good + "# a comment of the editor, just dropped\n", 0)
        for bad, why in (
            ("solve it", "upper-case"),
            ("Solve " + "x" * 70, "76 characters"),
            ("Fix: solve it", "type prefix"),
            ("Solve it.", "full stop"),
            ("Merge a branch", "merge"),
            ("Update the solver", "vague"),
            ("Solve it\nat once", "blank line"),
            ("Solve it\n\n" + "x" * 73, "73 columns"),
            ("Solve it\n\nWhy.\n\nCo-Authored-By: someone", "trailer"),
            (f"Solve it\n\nAs {head[:9]} did.", "commit hash"),
            ("Solve it\n\nIt is robust.", "'robust'"),
            ("Solve it\n\nBy a.b" + "@" + "c.org.", "email"),
        ):
            assert why in check(bad, 1), bad
    with Tree({}) as t:  # whose own first message is no sentence
        out = run(t.root, tool, "--commits", "HEAD", status=1)
        assert "upper-case" in out, out
        git(t.root, "commit", "-q", "--allow-empty", "-m", good)
        run(t.root, tool, "--commits", "HEAD~1..HEAD")
    print("check_commit_message: OK")


def test_parse_cmds() -> None:
    tool = f"{DOCS}/parse_cmds.py"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "parameters.toml"
        path.write_text('[phys]\nsystem = "pipe"\nre = 1800\n')
        run(REPO, tool, f"toml:{path}")
        path.write_text('[phys]\nsystem = "pipe"\nree = 1800\n')
        run(REPO, tool, f"toml:{path}", status=1)
        run(REPO, tool, f"toml:{path}.gone", status=1)
    run(REPO, tool, "solver", "--phys.system", "pipe", "--phys.re", "1800")
    run(REPO, tool, "solver", "--phys.ree", "1800", status=1)
    run(REPO, tool, "slover", "--phys.re", "1800", status=2)
    print("parse_cmds: OK")


def _capture(root: Path, scale: float = 1.0, **change) -> Path:
    """A capture of one text and one run, its numbers times *scale*."""
    run_dir = root / "runs" / "pipe"
    run_dir.mkdir(parents=True)
    (root / "texts").mkdir()
    (root / "texts" / "help.txt").write_text(change.get("text", "a\nb\n"))
    texts = {"help": {"exit": 0}} | change.get("texts", {})
    (root / "manifest.json").write_text(
        json.dumps({"texts": texts, "runs": {"pipe": {"exit": 0}}})
    )
    x = np.linspace(1.0, 2.0, 5) * scale
    stored = x.astype(change.get("dtype", "f8"))
    if "lost" in change:
        stored[change["lost"]] = np.nan
    np.savez(run_dir / "a.npz", x=stored)
    head = change.get("head", "# t E2")
    rows = [f"{i} {v:.15e}" for i, v in enumerate(x)]
    (run_dir / "stats.dat").write_text("\n".join([head, *rows]) + "\n")
    meta = {"git_hash": str(scale), "root": str(root), "t": x[0]}
    (run_dir / "meta.json").write_text(json.dumps(meta))
    if "extra" in change:
        (run_dir / "extra.txt").write_text("x")
    return root


def test_compare() -> None:
    tool = f"{REFACTOR}/compare.py"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        ref = _capture(root / "ref")
        close = _capture(root / "close", 1 + 1e-13)
        far = _capture(root / "far", 1 + 1e-9)
        run(REPO, tool, ref, _capture(root / "same"))
        run(REPO, tool, ref, close, status=1)
        run(REPO, tool, ref, close, "--rtol", "1e-12")
        out = run(REPO, tool, ref, far, "--rtol", "1e-12", status=1)
        for part in ("a.npz", "stats.dat", "meta.json"):
            assert part in out.partition("largest")[0], (part, out)
        run(REPO, tool, ref, far, "--allow", "run pipe")
        for k, (change, why) in enumerate(
            (
                ({"text": "b\na\n"}, "stdout differs"),
                ({"texts": {"more": {"exit": 0}}}, "text more: new text"),
                ({"texts": {"help": {"exit": 1}}}, "exit 0 -> 1"),
                ({"dtype": "f4"}, "float64"),
                ({"head": "# t E3"}, "header differs"),
                ({"extra": True}, "extra.txt new file"),
                ({"lost": 2}, "non-finite entries"),
            )
        ):
            new = _capture(root / f"new{k}", **change)
            out = run(REPO, tool, ref, new, "--rtol", "1e-6", status=1)
            assert why in out and "1 unallowed" in out, (why, out)
            if why == "extra.txt new file":
                out = run(REPO, tool, new, ref, status=1)
                assert "extra.txt missing" in out, out
            if why == "non-finite entries":  # nor is one gained
                tolerance = ("--rtol", "1e-6")
                out = run(REPO, tool, new, ref, *tolerance, status=1)
                assert why in out, out
        run(REPO, tool, ref, root / "new0", "--reorder", "help")
        out = run(REPO, tool, ref, close, "--only", "typo", status=1)
        assert "nothing to compare" in out
    print("compare: OK")


def test_fingerprint() -> None:
    tool = f"{REFACTOR}/analysis_fp.py"
    with tempfile.TemporaryDirectory() as tmp:

        def saved(name: str, schema: int = 1, **arrays) -> str:
            prefix = f"{tmp}/{name}"
            np.savez(f"{prefix}.npz", **arrays)
            Path(f"{prefix}.json").write_text(json.dumps({"pipe": schema}))
            return prefix

        x = np.array([0.0, np.nan, 2.0])
        ref = saved("ref", x=x)
        assert "0 diff" in run(REPO, tool, "compare", ref, saved("a", x=x))
        for k, (why, other) in enumerate(
            (
                ("array x: differs", {"x": -x}),  # -0.0 == 0.0
                ("array x: differs", {"x": x.astype("f4")}),
                ("array y: only in one", {"x": x, "y": x}),
                ("schema pipe: differs", {"x": x, "schema": 2}),
            )
        ):
            new = saved(f"b{k}", **other)
            assert why in run(REPO, tool, "compare", ref, new, status=1), why
    print("analysis_fp: OK")


def test_release() -> None:
    tool = f"{RELEASE}/prepare_release.py"
    with tempfile.TemporaryDirectory() as tmp:

        def tar(name: str, *files: str) -> Path:
            path = Path(tmp) / name
            with tarfile.open(path, "w") as t:
                for f in files:
                    info = tarfile.TarInfo(f)
                    info.size = 1
                    t.addfile(info, io.BytesIO(b"x"))
            return path

        sdist = tar("s.tar", "p-1/a.py", "p-1/PKG-INFO", "p-1/d/b.py")
        same = tar("same.tar", "a.py", "d/b.py")
        run(REPO, tool, "files", sdist, same)
        out = run(REPO, tool, "files", sdist, tar("x.tar", "a.py"), status=1)
        assert "only in the sdist: d/b.py" in out, out
        more = tar("y.tar", "a.py", "d/b.py", "lab/c.py")
        out = run(REPO, tool, "files", sdist, more, status=1)
        assert "only in the archive: lab/c.py" in out, out
        out = run(REPO, tool, "cut", "0.0.0", "--date", "tomorrow", status=2)
        assert "argument --date: invalid" in out, out
    sys.path.insert(0, str(REPO / RELEASE))
    from prepare_release import strip_pyproject
    from pypi_readme import plain_math

    text = (REPO / "pyproject.toml").read_text()
    stripped = strip_pyproject(text)
    assert "dnsjax-lab" in text and "dnsjax-lab" not in stripped
    for bad, error in (
        (lambda: strip_pyproject(stripped), SystemExit),
        (lambda: plain_math(r"\nabla u"), ValueError),
    ):
        try:
            bad()
        except error:
            continue
        raise AssertionError(f"no {error.__name__}")
    assert plain_math(r"\frac{1}{2}\pi r^2") == "1/2π r²"
    print("the release tools: OK")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for case in tests:
        case()
        print(f"  PASS  {case.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
