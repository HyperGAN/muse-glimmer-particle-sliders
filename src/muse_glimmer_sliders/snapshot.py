"""Identify a local snapshot by its contents, independent of its folder name."""

import argparse
import json
import os
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import MODEL

LOCK = json.loads(Path(__file__).with_name("model-lock.json").read_text())
REVISION = LOCK["revision"]
INDEX = "model.safetensors.index.json"


def _stamp(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _cache_file():
    root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "muse-glimmer-particle-sliders" / (REVISION + ".json")


def _cache_stamps(stamps):
    # The source can be a read-only shared model directory. Keep verification
    # receipts outside that directory and replace them atomically.
    cache = _cache_file()
    try:
        cache.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
        with NamedTemporaryFile("w", dir=cache.parent, delete=False) as f:
            json.dump(stamps, f)
        os.replace(f.name, cache)
    except OSError:
        pass  # A read-only cache only makes the next check slower.


def verify_snapshot(snapshot, *, recheck=False):
    """Check all metadata and hash new or changed shards before GPU loading."""
    root = Path(snapshot).resolve(strict=True)
    files = LOCK["files"]
    # Transformers can give an unsharded checkpoint or a template directory
    # precedence over the files whose digests are pinned here.
    for name in (
        "model.safetensors",
        "chat_templates",
        "added_tokens.json",
        "special_tokens_map.json",
    ):
        if (root / name).exists():
            raise ValueError(f"Unexpected override in the {MODEL} snapshot: {name}")
    cached = {}
    if not recheck:
        try:
            saved = json.loads(_cache_file().read_text())
            if isinstance(saved, dict):
                cached = saved
        except (OSError, ValueError):
            pass
    stamps = {}
    for name, entry in files.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or incomplete {name} for {MODEL} at {REVISION}")
        if name.endswith(".safetensors"):
            stamps[name] = [entry["sha256"], *_stamp(path)]
            if cached.get(name) == stamps[name]:
                continue
        with path.open("rb") as f:
            actual = file_digest(f, "sha256").hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"{name} differs from the pinned {MODEL} snapshot")
        if name in stamps and stamps[name][1:] != _stamp(path):
            raise ValueError(f"{name} changed during verification")
    if stamps != cached:
        _cache_stamps(stamps)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument(
        "--recheck", action="store_true", help="Hash even unchanged weight shards"
    )
    args = parser.parse_args(argv)
    verify_snapshot(args.snapshot, recheck=args.recheck)
    print(f"Verified {LOCK['repo']} at {REVISION}")
