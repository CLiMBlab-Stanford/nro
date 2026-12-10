"""Find and remove clutter that editing tools leave in a definitions store.

Only recognized clutter is removed: idle edit locks, editor drafts, notebook
checkpoints, Python caches, editor backups, and the empty folders of retired
categories. Managed definitions, secrets, Git metadata, and the store's own
manifest and lock are never candidates.
"""

from __future__ import annotations

import fcntl
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from nro.definitions.editor import DRAFT_DIRECTORY
from nro.definitions.migrations import LEGACY_CATEGORIES, MANAGED_CATEGORIES

KINDS = ("edit lock", "draft", "notebook checkpoint", "python cache", "editor backup")
_SKIPPED = {".git", ".definition-secrets"}


@dataclass(frozen=True)
class Clutter:
    """One removable file or folder, relative to the store."""

    path: Path
    kind: str


def _idle_lock(path: Path) -> bool:
    try:
        descriptor = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    finally:
        os.close(descriptor)
    return True


def _draft_owner(path: Path) -> int | None:
    name = path.name
    return int(name[5:]) if name.startswith("user-") and name[5:].isdigit() else None


def find_clutter(root: Path, *, all_users: bool = False) -> list[Clutter]:
    """Return removable clutter under the managed and retired categories of ``root``.

    Drafts belong to the user whose ID names their folder, and only the current
    user's drafts are returned unless ``all_users`` is set. An edit lock is
    returned only when no editor holds it.
    """
    root = Path(root)
    found: list[Clutter] = []
    for category in (*MANAGED_CATEGORIES, *LEGACY_CATEGORIES):
        directory = root / category
        if directory.is_symlink() or not directory.is_dir():
            continue
        for parent, directories, names in os.walk(directory):
            here = Path(parent)
            kept = []
            for name in sorted(directories):
                path = here / name
                if name in _SKIPPED or path.is_symlink():
                    continue
                if name == DRAFT_DIRECTORY:
                    for owner in sorted(path.iterdir()):
                        uid = _draft_owner(owner)
                        if owner.is_dir() and (all_users or uid == os.geteuid()):
                            found.append(Clutter(owner.relative_to(root), "draft"))
                elif name == ".ipynb_checkpoints":
                    found.append(Clutter(path.relative_to(root), "notebook checkpoint"))
                elif name == "__pycache__":
                    found.append(Clutter(path.relative_to(root), "python cache"))
                else:
                    kept.append(name)
            directories[:] = kept
            for name in sorted(names):
                path = here / name
                if path.is_symlink():
                    continue
                if name.startswith(".") and name.endswith(".edit.lock"):
                    if _idle_lock(path):
                        found.append(Clutter(path.relative_to(root), "edit lock"))
                elif name.endswith("~"):
                    found.append(Clutter(path.relative_to(root), "editor backup"))
    return found


def _remove_empty(directory: Path, *, keep: bool) -> None:
    if not directory.is_dir() or directory.is_symlink():
        return
    try:
        for path in sorted(directory.rglob("*"), reverse=True):
            if path.is_dir() and not path.is_symlink() and not any(path.iterdir()):
                path.rmdir()
        if not keep and not any(directory.iterdir()):
            directory.rmdir()
    except PermissionError:
        return


def remove_clutter(root: Path, clutter: list[Clutter]) -> tuple[list[Clutter], list[Clutter]]:
    """Remove ``clutter`` and the empty folders it leaves.

    Returns the removed and the kept items. An item is kept when an editor
    acquired its lock since it was found, or when permissions prevent removal.
    """
    root = Path(root)
    removed: list[Clutter] = []
    kept: list[Clutter] = []
    for item in clutter:
        path = root / item.path
        try:
            if item.kind == "edit lock":
                if not _idle_lock(path):
                    kept.append(item)
                    continue
                path.unlink(missing_ok=True)
            elif path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        except PermissionError:
            kept.append(item)
            continue
        removed.append(item)
    for category in (*MANAGED_CATEGORIES, *LEGACY_CATEGORIES):
        for drafts in (root / category).rglob(DRAFT_DIRECTORY):
            _remove_empty(drafts, keep=False)
    for category in LEGACY_CATEGORIES:
        _remove_empty(root / category, keep=False)
    return removed, kept
