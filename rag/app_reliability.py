from __future__ import annotations

import sqlite3
from typing import Callable, Iterator

from .gemini_client import GeminiClientError
from .privacy import GeminiConsentRequired


def public_store_error(exc: Exception) -> str:
    if isinstance(exc, (sqlite3.OperationalError, sqlite3.DatabaseError)):
        return "Local data storage is unavailable or could not be opened."
    if isinstance(exc, (PermissionError, OSError)):
        return "The local data directory is inaccessible."
    if isinstance(exc, ValueError):
        message = str(exc)
        if "dimension" in message.lower() or "embed_dim" in message.lower():
            return "The existing vector store is incompatible with this configuration."
    return "The local vector store could not be initialized."


def public_gemini_error(exc: Exception) -> str:
    if isinstance(exc, GeminiConsentRequired):
        return "Gemini data-processing acknowledgement is required."
    if isinstance(exc, GeminiClientError):
        return str(exc)
    if isinstance(exc, ValueError):
        return "Gemini configuration is missing or invalid."
    return "Gemini could not be initialized."


def delete_document_safely(store, name: str) -> tuple[bool, str]:
    try:
        deleted = store.delete_document(name)
    except Exception:
        return False, "The document could not be deleted. Existing indexed data was left unchanged."
    if not deleted:
        return False, "The document could not be found in the local index."
    return True, "Document deleted."


def reload_store_safely(store) -> tuple[bool, str]:
    try:
        store.reload()
    except Exception:
        return False, "The local index could not be reloaded or rebuilt. Existing data was preserved."
    return True, "The local index was reloaded."


def retrieve_safely(
    operation: Callable,
) -> tuple[bool, object | None, str]:
    try:
        return True, operation(), ""
    except GeminiClientError as exc:
        return False, None, str(exc)
    except Exception:
        return False, None, "Relevant documents could not be retrieved. Please try again."


def generate_safely(
    operation: Callable,
) -> tuple[bool, Iterator[str] | str | None, str]:
    try:
        return True, operation(), ""
    except GeminiClientError as exc:
        return False, None, str(exc)
    except Exception:
        return False, None, "The answer could not be generated. Please try again."
