#!/usr/bin/env python3
"""Fetch, copy and verify the external data files listed in data/manifest.json.

Standard library only. Modes:

  fetch_data.py                     download every missing file; regenerate missing derived
                                    files (entries with "derived_from") from their parent
  fetch_data.py --copy-from DIR     copy matching files from a local directory
  fetch_data.py --verify            check size and SHA-256 of every present file
  fetch_data.py --write-markdown    regenerate data/MANIFEST.md from the manifest

With --record, the SHA-256, size and retrieval date of a file whose manifest
digest is null are written back to manifest.json after it is copied or
downloaded. Files absent during --verify are reported as missing and are not
an error unless --strict is given.

The data directory is $LUNAR_ODTS_DATA if set, otherwise <repo>/data.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "data" / "manifest.json"
MARKDOWN = REPO / "data" / "MANIFEST.md"
CHUNK = 1 << 20
# Derived GRGM1200A files are truncated to this degree (the only derivation in the manifest).
DERIVED_GRGM_N_MAX = 100


def data_dir() -> Path:
    env = os.environ.get("LUNAR_ODTS_DATA")
    return Path(env) if env else REPO / "data"


def load_manifest(path: Path = MANIFEST) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_manifest(manifest: dict, path: Path = MANIFEST) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def check_file(entry: dict, path: Path) -> str | None:
    """Return None if the file matches the manifest, else a message."""
    size = path.stat().st_size
    if size != entry["size"]:
        return f"size {size}, manifest says {entry['size']}"
    if entry["sha256"] is not None:
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            return f"sha256 {digest}, manifest says {entry['sha256']}"
    return None


def record(entry: dict, path: Path, retrieved: str) -> None:
    entry["sha256"] = sha256_file(path)
    entry["size"] = path.stat().st_size
    entry["retrieved"] = retrieved


def download(url: str, part: Path) -> None:
    """Stream ``url`` into the .part file ``part``."""
    part.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "lunar-odts-fetch"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
        shutil.copyfileobj(resp, out, CHUNK)


def truncate_grgm(src, dst, n_max: int = 100) -> int:
    """Write the GRGM1200A rows with degree <= ``n_max`` to ``dst``.

    ``src`` is the PDS .tab file: one header line, then rows
    ``n, m, C, S, sigC, sigS`` separated by commas. The header line is kept
    unchanged. Rows are filtered by degree and then sorted by (n, m); the
    input row order is not assumed. Returns the number of rows written.
    """
    rows = []
    with open(src, encoding="ascii") as fh:
        header = fh.readline()
        for line in fh:
            if not line.strip():
                continue
            fields = line.split(",")
            n, m = int(fields[0]), int(fields[1])
            if n <= n_max:
                rows.append((n, m, line if line.endswith("\n") else line + "\n"))
    rows.sort(key=lambda r: (r[0], r[1]))
    with open(dst, "w", encoding="ascii") as out:
        out.write(header if header.endswith("\n") else header + "\n")
        out.writelines(r[2] for r in rows)
    return len(rows)


def markdown_table(manifest: dict) -> str:
    lines = [
        "# Data manifest",
        "",
        "External files used by this repository. They are not committed. "
        "`python scripts/fetch_data.py` downloads the missing ones into `data/kernels/` and "
        "`data/gravity/`; `python scripts/fetch_data.py --verify` checks the size and SHA-256 of "
        "every file present against `data/manifest.json`. Set `LUNAR_ODTS_DATA` to use another "
        "data directory. A SHA-256 shown as `pending` has not been recorded yet.",
        "",
        "| Name | URL | Size (bytes) | SHA-256 | Retrieved | Purpose |",
        "|---|---|---|---|---|---|",
    ]
    for e in manifest["files"]:
        sha = f"`{e['sha256']}`" if e["sha256"] else "pending"
        got = e["retrieved"] or "pending"
        lines.append(
            f"| `{e['name']}` | <{e['url']}> | {e['size']:,} | {sha} | {got} | {e['purpose']} |"
        )
    lines += [
        "",
        "The files are not committed. Fetch the missing ones with `python scripts/fetch_data.py`, "
        "or copy them from a local directory with `--copy-from DIR`, then check them with "
        "`python scripts/fetch_data.py --verify` (add `--strict` to treat missing files as errors). "
        "Downloads go to a `.part` file and are renamed only after the size matches; a mismatch "
        "deletes the partial file and exits with a non-zero status. For a file whose SHA-256 is "
        "still pending, `--record` writes the digest, size and date into `data/manifest.json`, and "
        "`--write-markdown` regenerates this table from it. NAIF replaces the high-precision Earth "
        "file every few days and does not keep old versions, so the copy used here "
        "(`earth_000101_270222_261126.bpc`, from "
        "<https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/>) is downloaded from the "
        "`data-v1` release of this repository. An entry with a parent "
        "(`grgm1200a_n100.tab`, from `gggrx_1200a_sha.tab`) is not downloaded: the fetch script "
        "regenerates it by degree truncation when it is missing, and its URL is the parent's.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--copy-from", metavar="DIR", help="copy matching files from a local directory")
    ap.add_argument("--verify", action="store_true", help="verify every present file")
    ap.add_argument("--record", action="store_true", help="write digests of newly obtained files to the manifest")
    ap.add_argument("--strict", action="store_true", help="with --verify, treat missing files as errors")
    ap.add_argument("--write-markdown", action="store_true", help="regenerate data/MANIFEST.md")
    ap.add_argument("--truncate-grgm", metavar="DST", help="write the GRGM1200A degree-limited copy to DST")
    ap.add_argument("--n-max", type=int, default=100, help="maximum degree for --truncate-grgm (default 100)")
    args = ap.parse_args(argv)

    manifest = load_manifest(MANIFEST)
    root = data_dir()
    entries = manifest["files"]
    today = dt.date.today().isoformat()
    status = 0

    if args.write_markdown:
        MARKDOWN.write_text(markdown_table(manifest), encoding="utf-8")
        print(f"wrote {MARKDOWN}")
        return 0

    if args.truncate_grgm:
        src = root / next(e["path"] for e in entries if e["name"] == "gggrx_1200a_sha.tab")
        n = truncate_grgm(src, args.truncate_grgm, args.n_max)
        print(f"wrote {n} rows with n <= {args.n_max} to {args.truncate_grgm}")
        return 0

    if args.verify:
        n_ok = n_missing = n_bad = 0
        for e in entries:
            p = root / e["path"]
            if not p.is_file():
                print(f"MISSING {e['name']}")
                n_missing += 1
                continue
            msg = check_file(e, p)
            if msg:
                print(f"FAIL    {e['name']}: {msg}")
                n_bad += 1
            elif e["sha256"] is None:
                print(f"UNHASHED {e['name']}: size ok, no sha256 in manifest")
                n_bad += 1
            else:
                print(f"ok      {e['name']}")
                n_ok += 1
        print(f"{n_ok} ok, {n_missing} missing, {n_bad} failed")
        if n_bad or (args.strict and n_missing):
            status = 1
        return status

    by_name = {e["name"]: e for e in entries}
    for e in entries:
        dest = root / e["path"]
        part = dest.with_name(dest.name + ".part")
        if e.get("derived_from") and not dest.is_file():
            parent = root / by_name[e["derived_from"]]["path"]
            if not parent.is_file():
                print(f"SKIP {e['name']}: parent {e['derived_from']} is missing", file=sys.stderr)
                status = 1
                continue
            truncate_grgm(parent, part, DERIVED_GRGM_N_MAX)
            msg = check_file(e, part)
            if msg:
                part.unlink(missing_ok=True)
                print(f"FAIL {e['name']}: {msg}; part file deleted", file=sys.stderr)
                status = 1
                continue
            part.rename(dest)
            print(f"derived {e['name']} from {e['derived_from']}")
            continue
        if dest.is_file():
            if args.record and e["sha256"] is None and check_file(e, dest) is None:
                record(e, dest, e["retrieved"] or today)
                save_manifest(manifest)
                print(f"recorded {e['name']} sha256 {e['sha256']}")
            continue
        if args.copy_from:
            src = Path(args.copy_from) / e["name"]
            if not src.is_file():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, part)
            action, when = "copied", f"{today} (copied from {Path(args.copy_from).name})"
        else:
            print(f"downloading {e['url']}")
            try:
                download(e["url"], part)
            except Exception as exc:  # network or HTTP error
                part.unlink(missing_ok=True)
                print(f"FAIL {e['name']}: {exc}", file=sys.stderr)
                status = 1
                continue
            action, when = "downloaded", today
        msg = check_file(e, part)
        if msg:
            part.unlink(missing_ok=True)
            print(f"FAIL {e['name']}: {msg}; part file deleted", file=sys.stderr)
            status = 1
            continue
        part.rename(dest)
        digest = sha256_file(dest)
        print(f"{action} {e['name']} sha256 {digest}")
        if e["sha256"] is None and args.record:
            record(e, dest, e["retrieved"] or when)
            save_manifest(manifest)
            print(f"recorded {e['name']}")
    return status


if __name__ == "__main__":
    sys.exit(main())
