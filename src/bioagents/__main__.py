"""`python -m bioagents` -- the front door to every built agent. See `bioagents.cli`."""

from __future__ import annotations

import sys

from bioagents.cli import main

if __name__ == "__main__":
    sys.exit(main())
