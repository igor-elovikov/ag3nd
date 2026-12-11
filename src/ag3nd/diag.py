"""Diagnostics log: operations report suspicious results here (and to stderr) instead of failing silently.

Inside a piece build the messages are captured into the piece card under `warnings:`.
"""
from __future__ import annotations

import contextlib
import sys

_STACK: list[list[str]] = []
QUIET = False


def warn(msg: str, hint: str | None = None) -> None:
    text = msg if not hint else f"{msg} (hint: {hint})"
    if _STACK:
        if text not in _STACK[-1]:
            _STACK[-1].append(text)
    if not QUIET:
        print(f"[ag3nd warning] {text}", file=sys.stderr)


@contextlib.contextmanager
def capture(prefix: str | None = None):
    """Collect warnings emitted inside the block: `with capture() as log: ...`.
    When nested, messages propagate outward (prefixed with `[prefix]` if given)."""
    log: list[str] = []
    _STACK.append(log)
    try:
        yield log
    finally:
        _STACK.pop()
        if _STACK:  # propagate to outer capture too
            for t in log:
                t2 = f"[{prefix}] {t}" if prefix and not t.startswith(f"[{prefix}]") else t
                if t2 not in _STACK[-1]:
                    _STACK[-1].append(t2)
