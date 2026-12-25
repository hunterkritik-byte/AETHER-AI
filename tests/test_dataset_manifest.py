import hashlib
import json

import pytest

from aether.dataset_manifest import verify_manifest


def write_manifest(tmp_path, *, approved=True, license_name="CC0-1.0"):
    dataset = tmp_path / "corpus.txt"
    dataset.write_text("public synthetic test corpus", encoding="utf-8")
    manifest = {
        "name": "synthetic-test-corpus",
        "version": "1.0",
        "source": "https://example.org/synthetic-test-corpus",
        "license": license_name,
        "permitted_use": "testing",
        "collection_date": "2026-12-25",
        "path": "corpus.txt",
        "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "approved_for_training": approved,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_manifest_verifies_hash_and_provenance(tmp_path):
    result = verify_manifest(write_manifest(tmp_path))
    assert result["name"] == "synthetic-test-corpus"
    assert result["approved_for_training"] is True


def test_manifest_rejects_unapproved_dataset(tmp_path):
    with pytest.raises(ValueError, match="not explicitly approved"):
        verify_manifest(write_manifest(tmp_path, approved=False))


def test_manifest_rejects_unknown_license(tmp_path):
    with pytest.raises(ValueError, match="license"):
        verify_manifest(write_manifest(tmp_path, license_name="unknown"))


def test_manifest_rejects_hash_mismatch(tmp_path):
    path = write_manifest(tmp_path)
    (tmp_path / "corpus.txt").write_text("changed after manifest", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_manifest(path)


def test_manifest_rejects_path_escape(tmp_path):
    path = write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["path"] = "../outside.txt"
    (tmp_path.parent / "outside.txt").write_text("not allowed", encoding="utf-8")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="inside the manifest"):
        verify_manifest(path)
