---
paths:
  - "src/**/*.py"
  - "tests/**/*.py"
  - "scripts/**/*.py"
  - "lab/src/**/*.py"
  - "lab/tests/**/*.py"
  - "lab/scripts/**/*.py"
---

# Docstrings and comments

- A function, method or class docstring states its contract first:
  what it does, its arguments and return, and what a caller relies on
  (donation, sharding, units, invariants). The why takes a couple of
  sentences, more only where an exception is warranted. A derivation
  stays with the function whose math it is: tighten its wording, never
  drop a step or a result.
- Measurements (timings, A/B results, tables, the machine), rejected
  alternatives and history go in the `docs/design/` page that the module
  docstring's closing "Design notes" section names (`lab/docs/design/`
  for the lab; a lab module that names no page still holds them in that
  section), one titled entry per topic, which the docstring relying on
  it names by title (`check_refs.py` resolves them). An entry gives the
  choice, its reason and the number that decides it, not the sweep
  behind it: a result of the discretization, a memory figure or an
  operation count, with its conditions and the script that reproduces
  it. A timing comes from a cluster or a GPU and names the hardware,
  never from a laptop: a choice timed on a laptop alone rests on its
  operation count.
  Where the reason is mathematical, a superseded alternative needs no
  measured failure. Keep a date only where a reader needs it to tell
  whether their data predates a change.
- A comment says what the next lines do, or why, in a sentence or two;
  longer reasoning is a Design notes entry.
- Describe dnsjax on its own terms, and credit each method to its
  published source.
- Language, in docstrings, comments and the `description=` / `help=`
  strings that `--help` renders, is that of the human docs: Oxford
  spelling (-ize; British -our, -re, -lling), plain words (no "oracle",
  "flagship" or "anchor" for a reference value; the Pallas kernel is
  "custom"), and no reference to a development machine ("this box").
- Docstring math is LaTeX: inline `` `$...$` ``, display `.. math::`.
  A docstring containing a backslash is raw (`r"""`): in a plain one
  `\t` becomes a TAB and a trailing `\` eats its newline.
