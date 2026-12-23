# Refactoring tools

A regression check for behaviour-preserving refactors, and tools that
find what to refactor and what the tests miss. Each script's module
docstring is its manual.

| Script | What it does |
|---|---|
| `verify.py` | checks a commit out into a throwaway worktree, captures it, and compares the capture with a reference |
| `capture.py` | the behavioural fingerprint of a tree, through its public command lines only: every flow's `--help` and `--sample-toml`, short fixed-seed runs of every flow, scheme and start mode with variants, resumes, streams and transient growth, their outputs and HLO fingerprints |
| `compare.py` | diffs two captures, bitwise for arrays and streams, structurally for metadata; `--logs` adds the printed lines, reviewed differences are allowed by pattern, and `--rtol` accepts round-off, for a change of JAX version |
| `refingerprint.py` | recomputes a capture's HLO fingerprints from its kept dumps |
| `analysis_fp.py` | fingerprints the JAX-free analysis API on a capture's snapshots, and compares two fingerprints bitwise |
| `check_imports.py` | checks, without importing, that every `dnsjax` / `dnsjax_lab` import in the repository resolves |
| `prose_scan.py` | lists the lab's vocabulary in the core's prose, for review |
| `dead_code.py` | lists the definitions that no program, or only a test, reaches, and copied blocks of statements |
| `mutate.py` | plants defects one at a time in throwaway worktrees and reports which of them a test notices |
