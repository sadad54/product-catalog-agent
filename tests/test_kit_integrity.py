"""Proves the vendored kit files are byte-for-byte what the kit shipped."""

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = json.loads((ROOT / "kit_manifest.json").read_text())


@pytest.mark.parametrize("rel_path", sorted(MANIFEST["sha256"]))
def test_kit_file_unchanged(rel_path):
    digest = hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
    assert digest == MANIFEST["sha256"][rel_path], f"{rel_path} differs from kit commit {MANIFEST['commit']}"
