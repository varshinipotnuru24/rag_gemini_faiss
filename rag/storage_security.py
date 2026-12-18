from __future__ import annotations

import os
import stat
from pathlib import Path


DIRECTORY_MODE = 0o700
FILE_MODE = 0o600


def resolve_contained_path(base_dir: str | Path, candidate: str | Path) -> Path:
    base = Path(base_dir).expanduser()
    candidate_path = Path(candidate).expanduser()
    if not candidate_path.is_absolute():
        candidate_path = base / candidate_path

    base_resolved = base.resolve(strict=False)
    candidate_resolved = candidate_path.resolve(strict=False)
    try:
        candidate_resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError("Storage path is outside the configured data directory") from exc
    return candidate_resolved


def prepare_private_directory(
    directory: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    path = Path(directory).expanduser()
    if base_dir is not None:
        path = resolve_contained_path(base_dir, path)

    try:
        path.mkdir(parents=True, exist_ok=True)
    except (OSError, FileExistsError) as exc:
        raise RuntimeError("Storage directory is unavailable or inaccessible") from exc

    if path.is_symlink():
        raise RuntimeError("Storage directory is a symbolic link")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise RuntimeError("Storage directory is unavailable or inaccessible") from exc
    if not resolved.is_dir():
        raise RuntimeError("Storage path is not a directory")

    apply_private_permissions(resolved, directory=True)
    return resolved


def apply_private_permissions(path: str | Path, *, directory: bool = False) -> None:
    target = Path(path)
    if os.name == "nt":
        return
    try:
        os.chmod(target, DIRECTORY_MODE if directory else FILE_MODE)
    except (OSError, FileNotFoundError):
        if directory:
            raise RuntimeError("Storage directory permissions could not be applied")
        return


def secure_storage_files(directory: str | Path) -> None:
    root = Path(directory)
    for name in (
        "chunks.db",
        "chunks.db-wal",
        "chunks.db-shm",
        "faiss.index",
    ):
        path = root / name
        if path.exists() and not path.is_symlink():
            apply_private_permissions(path)
    for temporary in root.glob(".faiss-*.tmp"):
        if temporary.is_file() and not temporary.is_symlink():
            apply_private_permissions(temporary)


def is_owner_only_permissions(path: str | Path) -> bool:
    if os.name == "nt":
        return True
    mode = stat.S_IMODE(Path(path).stat().st_mode)
    return mode & 0o077 == 0
