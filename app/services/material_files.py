"""Files that processing makes from a lesson material. They hold its text, so they are deleted with it."""

import logging
from collections.abc import Iterable

from app.exceptions import StorageUnavailable
from app.storage import S3Storage

logger = logging.getLogger(__name__)


def derived_keys(storage: S3Storage, file_key: str) -> list[str]:
    """The keys the Lambdas write for one material file (lambdas/ in the infra repository)."""
    text_key = f"ocr-results/{file_key}.extracted.txt"
    keys = [text_key, f"ocr-results/{file_key}.extracted.json", f"ocr-status/{file_key}.json"]
    try:
        # study material drafts: one object for every generation
        drafts = storage.list_objects(f"llm-results/{file_key}.extracted.txt/")
    except StorageUnavailable:
        logger.error("Drafts of %s were not deleted: cannot list them", file_key)
        return keys
    return keys + [item["key"] for item in drafts]


def delete_with_derived(storage: S3Storage, keys: Iterable[str | None]) -> None:
    """Deletes files of a course; for lesson materials also what was made from them.
    Never raises: the database rows are already gone, and the user's request has succeeded."""
    everything = []
    for key in keys:
        if not key:
            continue
        everything.append(key)
        if "/material/" in key:
            everything += derived_keys(storage, key)
    storage.delete_many(everything)
