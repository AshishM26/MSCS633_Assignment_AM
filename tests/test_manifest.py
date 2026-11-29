import json

import pytest

from fairness_lab.run import (
    OPTIONAL_ARTIFACTS, REQUIRED_ARTIFACTS, manifest, verify_manifest,
)


def make_outputs(path):
    for name in REQUIRED_ARTIFACTS:
        (path/name).write_text(f'contents of {name}')
    (path/OPTIONAL_ARTIFACTS[0]).write_text('local interpretation')
    manifest(path)


def test_optional_absence_and_present_hash_mismatch(tmp_path):
    make_outputs(tmp_path)
    optional = tmp_path/OPTIONAL_ARTIFACTS[0]
    assert verify_manifest(tmp_path) == []
    optional.unlink()
    assert verify_manifest(tmp_path) == []
    optional.write_text('altered interpretation')
    assert any('Hash mismatch' in error for error in verify_manifest(tmp_path))


def test_required_missing_and_hash_mismatch(tmp_path):
    make_outputs(tmp_path)
    target = tmp_path/REQUIRED_ARTIFACTS[0]
    target.write_text('corrupted')
    assert any('Hash mismatch' in error for error in verify_manifest(tmp_path))
    target.unlink()
    assert any('Missing required' in error for error in verify_manifest(tmp_path))
    with pytest.raises(FileNotFoundError):
        manifest(tmp_path)


def test_manifest_cannot_omit_a_required_entry(tmp_path):
    make_outputs(tmp_path)
    path = tmp_path/'experiment_manifest.json'
    data = json.loads(path.read_text())
    del data['required'][REQUIRED_ARTIFACTS[0]]
    path.write_text(json.dumps(data))
    assert verify_manifest(tmp_path) != []
