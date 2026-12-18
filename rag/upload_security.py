from __future__ import annotations

import os
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


MAX_UPLOAD_BYTES = 100 * 1024 * 1024
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")
_SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]")


def sanitize_server_diagnostic(
    exc: Exception,
    secrets: tuple[str, ...] = (),
) -> str:
    diagnostic = str(exc)
    for secret in secrets:
        if secret:
            diagnostic = diagnostic.replace(secret, "[REDACTED]")
    diagnostic = re.sub(
        r"[A-Z]:[\\/][^\s]+",
        "[LOCAL_PATH]",
        diagnostic,
    )
    diagnostic = re.sub(
        r"AIza[0-9A-Za-z_-]{20,}",
        "[REDACTED]",
        diagnostic,
    )
    diagnostic = re.sub(
        r"((?:api[_-]?key|token|authorization))\s*[=:]\s*[^\s]+",
        r"\1=[REDACTED]",
        diagnostic,
        flags=re.IGNORECASE,
    )
    diagnostic = re.sub(
        r"/(?:[^/\s]+/)*[^/\s]+",
        "[LOCAL_PATH]",
        diagnostic,
    )
    return " ".join(diagnostic.split())[:500]


def sanitize_upload_filename(filename: str) -> str:
    if not isinstance(filename, str) or not filename:
        raise ValueError("Invalid upload filename")
    if "/" in filename or "\\" in filename:
        raise ValueError("Unsafe upload filename")
    if _CONTROL_CHARACTERS.search(filename):
        raise ValueError("Unsafe upload filename")
    if filename in {".", ".."}:
        raise ValueError("Unsafe upload filename")

    safe = _SAFE_FILENAME.sub("_", filename).strip(" .")
    safe = safe[-255:]
    if not safe or safe in {".", ".."}:
        raise ValueError("Unsafe upload filename")
    return safe


def validate_upload_size(upload, max_bytes: int = MAX_UPLOAD_BYTES) -> int:
    size = getattr(upload, "size", None)
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError("Unable to determine upload size")
    if size < 0:
        raise ValueError("Invalid upload size")
    if size > max_bytes:
        raise ValueError(
            f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit"
        )
    return size


def prepare_upload_directory(directory: str | Path) -> Path:
    root = Path(directory)
    try:
        root.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, OSError) as exc:
        raise ValueError("Unsafe upload directory") from exc
    try:
        if root.is_symlink():
            raise ValueError("Unsafe upload directory")
        root = root.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError("Upload directory is unavailable") from exc
    if not root.is_dir():
        raise ValueError("Upload directory is unavailable")
    return root


def write_upload_to_temporary_file(
    upload,
    directory: str | Path,
    filename: str,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Path:
    safe_name = sanitize_upload_filename(filename)
    expected_size = validate_upload_size(upload, max_bytes)
    root = prepare_upload_directory(directory)

    suffix = Path(safe_name).suffix
    fd = -1
    temporary: Path | None = None
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=".upload-",
            suffix=suffix,
            dir=str(root),
        )
        temporary = Path(temp_name)
        os.chmod(temporary, stat.S_IRUSR | stat.S_IWUSR)

        with os.fdopen(fd, "wb") as output:
            fd = -1
            view = upload.getbuffer()
            written = output.write(view)
            output.flush()
            os.fsync(output.fileno())

        if written != expected_size or written > max_bytes:
            raise ValueError("Upload size changed while it was being read")
        if len(view) != expected_size:
            raise ValueError("Upload size changed while it was being read")
        return temporary
    except Exception:
        if fd >= 0:
            os.close(fd)
        if temporary is not None:
            cleanup_temp_upload(temporary, root)
        raise


def cleanup_temp_upload(path: str | Path, directory: str | Path) -> None:
    root = prepare_upload_directory(directory)
    candidate = Path(path)
    try:
        candidate_stat = candidate.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(candidate_stat.st_mode):
        raise ValueError("Refusing to remove an unsafe upload symlink")
    if not candidate.is_file():
        return

    candidate_resolved = candidate.resolve(strict=True)
    if candidate_resolved.parent != root:
        raise ValueError("Refusing to remove a file outside the upload directory")
    if not candidate.name.startswith(".upload-"):
        raise ValueError("Refusing to remove an unrelated file")
    candidate.unlink(missing_ok=True)


@contextmanager
def temporary_uploaded_file(
    upload,
    directory: str | Path,
    filename: str,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Iterator[Path]:
    root = prepare_upload_directory(directory)
    temporary = write_upload_to_temporary_file(
        upload,
        root,
        filename,
        max_bytes,
    )
    try:
        yield temporary
    finally:
        cleanup_temp_upload(temporary, root)
