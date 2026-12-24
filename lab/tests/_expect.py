"""The refusal check the lab's offline test scripts share."""

from __future__ import annotations

from collections.abc import Callable


def expect_value_error(fragment: str, call: Callable[[], object]) -> None:
    """*call* raises a ``ValueError`` whose message holds *fragment*."""
    try:
        call()
    except ValueError as exc:
        assert fragment in str(exc), f"{fragment!r} not in {exc}"
        return
    raise AssertionError(f"expected ValueError({fragment!r})")
