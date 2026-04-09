"""Legacy wrapper for the new preprocessing module."""

from __future__ import annotations

try:
    from .preprocessing import main
except ImportError:  # pragma: no cover - supports direct script execution
    from preprocessing import main  # type: ignore


if __name__ == "__main__":
    raise SystemExit(main())
