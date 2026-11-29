import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from lunar_odts import data

REPO = Path(__file__).resolve().parents[1]
LOCAL_KERNELS = [
    "de440s.bsp",
    "moon_pa_de440_200625.bpc",
    "moon_de440_250416.tf",
    "naif0012.tls",
    "pck00011.tpc",
]
KEYS = {"name", "path", "url", "size", "sha256", "retrieved", "purpose"}
OPTIONAL_KEYS = {"derived_from", "source"}


def _load_fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_data", REPO / "scripts" / "fetch_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def temp_manifest(tmp_path, monkeypatch):
    """A manifest and data directory in tmp_path holding one real file."""
    payload = b"lunar-odts test payload\n"
    (tmp_path / "kernels").mkdir()
    (tmp_path / "kernels" / "x.bin").write_bytes(payload)
    entry = {
        "name": "x.bin",
        "path": "kernels/x.bin",
        "url": "https://example.org/x.bin",
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "retrieved": "2026-01-01",
        "purpose": "test",
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": [entry]}))
    monkeypatch.setattr(data, "manifest_path", lambda: manifest)
    monkeypatch.setenv("LUNAR_ODTS_DATA", str(tmp_path))
    return tmp_path, manifest, entry


def test_manifest_loads_with_required_keys():
    raw = json.loads((REPO / "data" / "manifest.json").read_text())["files"]
    assert len(raw) == 11
    names = [e["name"] for e in raw]
    assert len(set(names)) == len(names)
    for e in raw:
        assert KEYS <= set(e) <= KEYS | OPTIONAL_KEYS
        assert e["url"].startswith("https://")
        assert isinstance(e["size"], int) and e["size"] > 0
    reg = data.registry()
    assert set(reg) == set(names)
    assert all(isinstance(v, data.DataFile) for v in reg.values())


def test_data_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("LUNAR_ODTS_DATA", str(tmp_path))
    assert data.data_dir() == tmp_path
    monkeypatch.delenv("LUNAR_ODTS_DATA")
    assert data.data_dir() == REPO / "data"


def test_verify_passes_on_correct_file(temp_manifest):
    tmp, _, _ = temp_manifest
    assert data.verify("x.bin") == tmp / "kernels" / "x.bin"


def test_verify_raises_on_wrong_hash(temp_manifest):
    _, manifest, entry = temp_manifest
    entry["sha256"] = "0" * 64
    manifest.write_text(json.dumps({"files": [entry]}))
    with pytest.raises(data.DataError, match="sha256"):
        data.verify("x.bin")


def test_verify_raises_on_wrong_size(temp_manifest):
    _, manifest, entry = temp_manifest
    entry["size"] += 1
    manifest.write_text(json.dumps({"files": [entry]}))
    with pytest.raises(data.DataError, match="size"):
        data.verify("x.bin")


def test_verify_raises_when_no_hash_recorded(temp_manifest):
    _, manifest, entry = temp_manifest
    entry["sha256"] = None
    manifest.write_text(json.dumps({"files": [entry]}))
    with pytest.raises(data.DataError, match="no sha256"):
        data.verify("x.bin")


def test_path_missing_file_names_fetch_script(temp_manifest):
    tmp, _, _ = temp_manifest
    (tmp / "kernels" / "x.bin").unlink()
    with pytest.raises(FileNotFoundError, match=r"scripts/fetch_data\.py"):
        data.path("x.bin")


def test_unknown_name_raises_keyerror(temp_manifest):
    with pytest.raises(KeyError):
        data.path("nope.bin")


def test_truncate_grgm_filters_and_sorts(tmp_path):
    fetch = _load_fetch_module()
    src = tmp_path / "in.tab"
    dst = tmp_path / "out.tab"
    src.write_text(
        "HEADER LINE, 1738.0, 4902.8\n"
        " 3, 1, 3.0e-6, 4.0e-6, 1e-9, 2e-9\n"
        " 150, 7, 9.9e-9, 9.9e-9, 1e-10, 1e-10\n"
        " 2, 0, -9.0e-5, 0.0, 1e-9, 0.0\n"
        " 100, 2, 1.0e-9, 2.0e-9, 1e-11, 1e-11\n"
        " 101, 0, 5.0e-9, 0.0, 1e-11, 0.0\n"
        " 3, 0, 1.0e-6, 0.0, 1e-9, 0.0\n"
    )
    n = fetch.truncate_grgm(src, dst, n_max=100)
    lines = dst.read_text().splitlines()
    assert n == 4
    assert lines[0] == "HEADER LINE, 1738.0, 4902.8"
    keys = [tuple(int(x) for x in ln.split(",")[:2]) for ln in lines[1:]]
    assert keys == [(2, 0), (3, 0), (3, 1), (100, 2)]


def test_fetch_check_file_and_markdown(tmp_path):
    fetch = _load_fetch_module()
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    entry = {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    assert fetch.check_file(entry, p) is None
    assert "size" in fetch.check_file({**entry, "size": 4}, p)
    assert "sha256" in fetch.check_file({**entry, "sha256": "0" * 64}, p)
    md = fetch.markdown_table(fetch.load_manifest())
    assert "de440s.bsp" in md and "pending" in md


@pytest.mark.parametrize("name", LOCAL_KERNELS)
def test_local_kernels_match_manifest(name, requires_data):
    requires_data(name)
    assert data.verify(name).is_file()


def test_derived_entry_points_to_parent():
    reg = data.registry()
    d = reg["grgm1200a_n100.tab"]
    assert d.derived_from == "gggrx_1200a_sha.tab"
    assert d.url == reg["gggrx_1200a_sha.tab"].url
    assert reg["de440s.bsp"].derived_from is None


def test_fetch_regenerates_derived_file(tmp_path, monkeypatch):
    fetch = _load_fetch_module()
    header = "HEADER LINE, 1738.0, 4902.8\n"
    parent_text = header + " 2, 0, -9.0e-5, 0.0, 1e-9, 0.0\n 150, 7, 9.9e-9, 9.9e-9, 1e-10, 1e-10\n"
    (tmp_path / "gravity").mkdir()
    parent = tmp_path / "gravity" / "parent.tab"
    parent.write_text(parent_text)
    derived_text = header + " 2, 0, -9.0e-5, 0.0, 1e-9, 0.0\n"
    entries = [
        {"name": "parent.tab", "path": "gravity/parent.tab", "url": "https://example.org/p",
         "size": len(parent_text), "sha256": hashlib.sha256(parent_text.encode()).hexdigest(),
         "retrieved": "x", "purpose": "t"},
        {"name": "child.tab", "path": "gravity/child.tab", "url": "https://example.org/p",
         "size": len(derived_text), "sha256": hashlib.sha256(derived_text.encode()).hexdigest(),
         "retrieved": "x", "purpose": "t", "derived_from": "parent.tab"},
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": entries}))
    monkeypatch.setattr(fetch, "MANIFEST", manifest)
    monkeypatch.setenv("LUNAR_ODTS_DATA", str(tmp_path))
    assert fetch.main([]) == 0
    assert (tmp_path / "gravity" / "child.tab").read_text() == derived_text
