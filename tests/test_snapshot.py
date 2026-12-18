from hashlib import sha256

import pytest

from muse_glimmer_sliders import snapshot


@pytest.fixture
def small_snapshot(tmp_path, monkeypatch):
    root = tmp_path / "download"
    root.mkdir()
    files = {}
    for name, value in (("config.json", b"{}"), ("part.safetensors", b"abcd")):
        (root / name).write_bytes(value)
        files[name] = {"size": len(value), "sha256": sha256(value).hexdigest()}
    monkeypatch.setitem(snapshot.LOCK, "files", files)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return root


def test_shard_cache_and_changed_contents(small_snapshot, monkeypatch):
    called = []
    original = snapshot.file_digest

    def observe(f, algo):
        called.append(f.name)
        return original(f, algo)

    monkeypatch.setattr(snapshot, "file_digest", observe)
    for recheck in (False, False, True):
        assert (
            snapshot.verify_snapshot(small_snapshot, recheck=recheck) == small_snapshot
        )
    assert sum(p.endswith(".safetensors") for p in called) == 2
    assert sum(p.endswith(".json") for p in called) == 3
    (small_snapshot / "part.safetensors").write_bytes(b"efgh")
    with pytest.raises(ValueError, match="differs"):
        snapshot.verify_snapshot(small_snapshot)


def test_incomplete_and_mixed_checkpoint(small_snapshot):
    (small_snapshot / "part.safetensors").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        snapshot.verify_snapshot(small_snapshot)
    (small_snapshot / "model.safetensors").touch()
    with pytest.raises(ValueError, match="override"):
        snapshot.verify_snapshot(small_snapshot)


def test_lock_is_the_bf16_release():
    files = snapshot.LOCK["files"]
    shards = [name for name in files if name.endswith(".safetensors")]
    assert len(shards) == 12
    assert "chat_template.jinja" in files and snapshot.INDEX in files
    assert all(len(row["sha256"]) == 64 for row in files.values())
