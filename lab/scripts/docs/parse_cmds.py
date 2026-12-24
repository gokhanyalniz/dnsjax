"""Parse-validate one documented command (JAX-free), one per process.

Usage: python parse_cmds.py <kind> <args...>
  kind = solver | twin | toml:<path> | twin-toml:<path>

Prints OK, or what is wrong, with exit status 1 (2 for another kind).

``twin-toml:<path>`` resolves a ``dnsjax-twin`` ``parameters.toml`` as
the driver does: ``[twin]`` is the entry point's own section and every
extension relevant to the flow rides beside it.  The snapshot layer
reads ``init.snapshot`` only where that path exists, so run it from a
directory without the parent snapshot to check the file alone (and to
leave a multi-GB snapshot unopened).
"""

import sys
from pathlib import Path


def main(kind: str, argv: list[str]) -> int:
    from dnsjax import bootstrap

    form, colon, path = kind.partition(":")
    twin = {"solver": False, "toml": False, "twin": True, "twin-toml": True}
    if form not in twin or bool(colon) != form.endswith("toml"):
        print(f"unknown kind {kind!r}: see the module docstring")
        return 2
    if colon and not Path(path).is_file():
        print(f"ERROR no such file: {path}")
        return 1
    options: dict = {"toml_path": Path(path) if colon else False}
    if twin[form]:
        from dnsjax_lab.twin.driver import TWIN_EXTENSION

        options |= {"own_extensions": (TWIN_EXTENSION,), "prog": "dnsjax-twin"}
    try:
        bootstrap.resolve_parameters(argv, **options)
    except SystemExit as e:
        print("SYSTEMEXIT", e.code)
        return 1 if e.code else 0
    except Exception as e:  # noqa: BLE001
        print("ERROR", type(e).__name__, str(e)[:400])
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
