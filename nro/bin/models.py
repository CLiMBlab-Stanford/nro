"""Deprecated alias for ``nro contrasts``."""

from __future__ import annotations

import sys


def main(argv=None, *, prog="nro models") -> None:
    """Run ``nro contrasts`` after a deprecation notice."""
    from nro.bin.contrasts import main as contrasts_main

    print("nro models is deprecated; use nro contrasts.", file=sys.stderr)
    contrasts_main(list(sys.argv[1:] if argv is None else argv), prog=prog)


if __name__ == "__main__":
    main()
