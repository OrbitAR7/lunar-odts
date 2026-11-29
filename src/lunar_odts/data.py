"""Registry of external data files.

The registry is read from ``data/manifest.json``, which is the single source
of truth for file names, locations, sizes and checksums. The files themselves
are not committed; ``scripts/fetch_data.py`` downloads or copies them.

Units and frames: none. This module deals only with file names, byte counts
and SHA-256 digests.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

__all__ = ["DataFile", "DataError", "data_dir", "manifest_path", "registry", "path", "verify", "sha256_file"]

_ENV_VAR = "LUNAR_ODTS_DATA"
_CHUNK = 1 << 20


class DataError(RuntimeError):
    """Raised when a data file does not match its manifest entry."""


@dataclass(frozen=True)
class DataFile:
    """One external file listed in the manifest.

    Attributes
    ----------
    name : str
        File name, unique within the manifest.
    path : str
        Path relative to the data directory, with forward slashes.
    url : str
        Download URL (https).
    size : int
        Size in bytes of the file as served by the source.
    sha256 : str or None
        Hex digest, or None while not yet recorded.
    retrieved : str or None
        Date retrieved (ISO date, optionally with a note), or None when not yet fetched.
    purpose : str
        What the file is used for.
    derived_from : str or None
        Name of the manifest entry this file is computed from (for example by degree truncation)
        instead of being downloaded. ``url`` is then the parent's URL. Default None.
    source : str or None
        Original URL when ``url`` is a mirror (the original is no longer served). Default None.
    """

    name: str
    path: str
    url: str
    size: int
    sha256: str | None
    retrieved: str | None
    purpose: str
    derived_from: str | None = None
    source: str | None = None


def _repo_data_dir() -> Path:
    # src/lunar_odts/data.py -> <repo>/data (editable or in-tree src layout)
    return Path(__file__).resolve().parents[2] / "data"


def manifest_path() -> Path:
    """Return the path of ``manifest.json`` inside the repository data folder."""
    return _repo_data_dir() / "manifest.json"


def data_dir() -> Path:
    """Return the directory holding the data files.

    Taken from the environment variable ``LUNAR_ODTS_DATA`` when set,
    otherwise ``<repo>/data`` relative to this package (src layout).
    """
    env = os.environ.get(_ENV_VAR)
    if env:
        return Path(env)
    return _repo_data_dir()


def registry() -> dict[str, DataFile]:
    """Load the manifest and return its entries keyed by file name."""
    with open(manifest_path(), encoding="utf-8") as fh:
        entries = json.load(fh)["files"]
    return {e["name"]: DataFile(**e) for e in entries}


def _entry(name: str) -> DataFile:
    reg = registry()
    if name not in reg:
        raise KeyError(f"{name!r} is not listed in {manifest_path()}")
    return reg[name]


def path(name: str) -> Path:
    """Return the local path of a registered data file.

    Raises
    ------
    KeyError
        If ``name`` is not in the manifest.
    FileNotFoundError
        If the file is absent. Run ``scripts/fetch_data.py`` to obtain it.
    """
    p = data_dir() / _entry(name).path
    if not p.is_file():
        raise FileNotFoundError(
            f"data file {name!r} not found at {p}; run scripts/fetch_data.py to fetch it"
        )
    return p


def sha256_file(p: str | Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify(name: str) -> Path:
    """Check the size and SHA-256 of a registered file against the manifest.

    Returns the file path on success.

    Raises
    ------
    FileNotFoundError
        If the file is absent.
    DataError
        If the size or digest differs from the manifest, or if the manifest
        has no digest recorded for the file.
    """
    entry = _entry(name)
    p = path(name)
    size = p.stat().st_size
    if size != entry.size:
        raise DataError(f"{name}: size {size} bytes, manifest says {entry.size}")
    if entry.sha256 is None:
        raise DataError(f"{name}: no sha256 recorded in the manifest")
    digest = sha256_file(p)
    if digest != entry.sha256:
        raise DataError(f"{name}: sha256 {digest}, manifest says {entry.sha256}")
    return p
