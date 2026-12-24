---
paths:
  - "README.md"
  - "CONTRIBUTING.md"
  - "docs/**/*.md"
  - "examples/**/README.md"
  - "scripts/README.md"
  - "tests/README.md"
  - "lab/**/README.md"
  - "lab/docs/**/*.md"
---

# Human-facing docs

- These docs are pointer-first: they name the docstring that holds the
  detail. Where one disagrees with a docstring, fix the docstring
  first.
- Spelling is Oxford: -ize (matching identifiers such as
  `check_laminarization`) with British -our, -re and -lling
  (centreline, modelling, travelling).
- Plain words, not fancy ones: never "flagship", "oracle" or "anchor".
  Do not call the Pallas kernel hand-written: "by hand" applies only
  to the first version (the README's "Use of AI" section). Make
  only mathematical claims, verified against the code, never
  phenomenological ones.
- Display math goes in ```` ```math ```` fences: GitHub's double-dollar
  blocks break on a line that starts with `-` or `+`. An inline `$...$`
  never spans a line break (GitHub renders it raw).
- GitHub's Markdown parser runs before the math renderer. In inline
  math `\,` and `\{` lose their backslash, `<` arrives double-escaped
  and `[a](b)` becomes a link: write `\ `, `\lbrace` / `\rbrace` and
  `\lt`, or use a math block. A `*`, or an `_` right after a prime or
  a closing bracket, can pair up as emphasis: write `\ast`, and the
  subscript before the prime (`\tau_s'`). A `$` directly after a
  hyphen or an en-dash does not open math.
- Em-dashes stay: a spaced hyphen ` - ` used as a dash becomes ` — `.
- `docs/pypi/README.md`, the README as PyPI shows it, is generated:
  never edit it, and after any change to `README.md` rerun
  `uv run python lab/scripts/release/pypi_readme.py` (a commit hook
  and CI's lint job fail on a stale copy).
