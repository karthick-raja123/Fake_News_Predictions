"""Legacy wrapper for the new prediction module."""

from __future__ import annotations

try:
    from .prediction import main
except ImportError:  # pragma: no cover - supports direct script execution
    from prediction import main  # type: ignore


if __name__ == "__main__":
    raise SystemExit(main())
