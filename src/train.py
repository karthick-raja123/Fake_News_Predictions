"""Legacy wrapper for the new training module."""

from __future__ import annotations

try:
    from .training import main
except ImportError:  # pragma: no cover - supports direct script execution
    from training import main  # type: ignore


if __name__ == "__main__":
    raise SystemExit(main())
