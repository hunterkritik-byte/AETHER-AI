"""Validate dataset manifests before training or evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {
    "name",
    "version",
    "source",
    "license",
    "permitted_use",
    "collection_date",
    "path",
    "sha256",
    "approved_for_training",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Verify provenance fields, explicit approval, and file integrity."""
    manifest_file = Path(manifest_path).resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("dataset manifest must be a JSON object")

    missing = sorted(REQUIRED_FIELDS - manifest.keys())
    if missing:
        raise ValueError(f"dataset manifest is missing fields: {', '.join(missing)}")
    for field in ("name", "version", "source", "license", "permitted_use", "collection_date"):
        if not isinstance(manifest[field], str) or not manifest[field].strip():
            raise ValueError(f"manifest field {field!r} must be a non-empty string")
    if manifest["license"].strip().lower() in {"unknown", "unspecified", "none"}:
        raise ValueError("dataset license must be identified before use")
    if manifest["approved_for_training"] is not True:
        raise ValueError("dataset is not explicitly approved for training")

    expected_hash = manifest["sha256"]
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ValueError("sha256 must be a 64-character hexadecimal digest")
    try:
        int(expected_hash, 16)
    except ValueError as exc:
        raise ValueError("sha256 must be hexadecimal") from exc

    if not isinstance(manifest["path"], str) or not manifest["path"].strip():
        raise ValueError("manifest path must be a non-empty relative path")
    if Path(manifest["path"]).is_absolute():
        raise ValueError("manifest path must be relative")
    dataset_file = (manifest_file.parent / manifest["path"]).resolve()
    if not dataset_file.is_relative_to(manifest_file.parent):
        raise ValueError("dataset path must remain inside the manifest directory")
    if not dataset_file.is_file():
        raise ValueError(f"dataset file does not exist: {dataset_file}")
    actual_hash = sha256_file(dataset_file)
    if actual_hash.lower() != expected_hash.lower():
        raise ValueError("dataset SHA-256 does not match the manifest")

    return {
        "name": manifest["name"],
        "dataset_path": str(dataset_file),
        "sha256": actual_hash,
        "license": manifest["license"],
        "permitted_use": manifest["permitted_use"],
        "approved_for_training": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    print(json.dumps(verify_manifest(args.manifest), indent=2))


if __name__ == "__main__":
    main()
