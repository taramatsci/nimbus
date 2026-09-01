"""End the current session. See ``nimbus.tools.login`` for the whole story."""

from __future__ import annotations

import sys

from .login import logout as main

__all__ = ["main"]

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
