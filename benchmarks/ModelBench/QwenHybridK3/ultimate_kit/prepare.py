#!/usr/bin/env python3
"""Create a new board-side bundle from the kit and verified release weights."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare(original, destination):
    kit = Path(__file__).resolve().parent
    overlay = kit / "overlay"
    source = json.loads((original / "route-b.json").read_bytes())
    manifest = json.loads((overlay / "route-b.json").read_bytes())
    for key in ("weights", "tokenizer_assets", "vocab_file", "vocab_sha256"):
        if source[key] != manifest[key]:
            raise ValueError(f"base release differs from overlay at {key}")
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        assets = [
            (w["path"], w["nbytes"], w["sha256"]) for w in manifest["weights"]
        ]
        tokenizer = {
            **manifest["tokenizer_assets"],
            manifest["vocab_file"]: manifest["vocab_sha256"],
        }
        assets.extend((name, None, sha) for name, sha in tokenizer.items())
        for name, nbytes, sha in assets:
            if Path(name).name != name:
                raise ValueError(f"unexpected asset path {name}")
            path = (original / name).resolve(strict=True)
            if (nbytes is not None and path.stat().st_size != nbytes) or (
                digest(path) != sha
            ):
                raise ValueError(f"release asset failed verification: {name}")
            os.link(path, bundle / name)
        for path in overlay.iterdir():
            shutil.copy2(path, bundle / path.name)
        shutil.copy2(kit / "server.py", bundle / "server.py")
        if (original / "pydeps").is_dir():
            (bundle / "pydeps").symlink_to(original / "pydeps")
        bundle.rename(destination)
    print(
        f"Verified {len(manifest['weights'])} weights and prepared {destination}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.release.resolve(), args.destination.resolve())
