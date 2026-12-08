"""Cache scientific-contract fingerprints inside an installation's environment.

Maintenance runs in the bootstrap interpreter, which lacks the scientific
dependencies that some modules import while canonicalizing their contracts.
``nro.site.shared_installation.publish`` therefore runs this module with the
installation's dependency environment.

Usage: python -m nro.site.fingerprint_warmup CHECKOUT REGISTRY_PATHS_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    """Warm the fingerprint cache for the registry described by argv."""
    from nro.orchestration.registry import Registry, RegistryPaths
    from nro.site.shared_installation import _warm_fingerprints

    checkout, encoded = sys.argv[1:] if argv is None else argv
    fields = json.loads(encoded)
    paths = RegistryPaths(
        **{key: value if key == "project" else Path(value) for key, value in fields.items()}
    )
    _warm_fingerprints(Registry(paths), Path(checkout))


if __name__ == "__main__":
    main()
