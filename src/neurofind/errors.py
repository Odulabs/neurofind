from __future__ import annotations

import re
from typing import Literal

_DANDI_ID_RE = re.compile(r"^(?:dandi:)?(\d{6})$", re.IGNORECASE)
_OPENNEURO_ID_RE = re.compile(r"^(?:openneuro:)?(ds\d{6})$", re.IGNORECASE)


class NeurofindError(Exception):
    """Base exception for user-facing neurofind errors."""

    def __init__(self, message: str, *, hint: str | None = None, exit_code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.exit_code = exit_code


class InvalidIdentifierError(NeurofindError):
    """Raised when a dataset identifier cannot be parsed as DANDI or OpenNeuro."""


class InvalidFilterError(NeurofindError):
    """Raised when CLI query/sync options are invalid."""


class EmptyIndexError(NeurofindError):
    """Raised when querying or auditing an empty local database."""


class DatasetNotFoundError(NeurofindError):
    """Raised when a requested dataset does not exist locally or remotely."""


class DatasetAccessError(NeurofindError):
    """Raised when a remote dataset is private or embargoed (401/403)."""


class RemoteSearchSyntaxError(NeurofindError):
    """Raised when a remote archive rejects a search query (400)."""


class ArchiveConnectionError(NeurofindError):
    """Raised when a remote archive API cannot be reached or fails repeatedly."""


def parse_dataset_identifier(raw: str) -> tuple[Literal["dandi", "openneuro"], str]:
    cleaned = raw.strip()
    if m := _DANDI_ID_RE.match(cleaned):
        return ("dandi", m.group(1))
    if m := _OPENNEURO_ID_RE.match(cleaned):
        return ("openneuro", m.group(1).lower())
    raise InvalidIdentifierError(
        f"Unrecognized dataset identifier: '{raw}'.",
        hint="Use a 6-digit DANDI ID (e.g. 'DANDI:000409' or '000409') or an OpenNeuro accession (e.g. 'OpenNeuro:ds002778' or 'ds002778').",
        exit_code=2,
    )