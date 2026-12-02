"""Cold, two-rank Route B restore using the production hybrid kernel fixture."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from route_b_prefix_cases import Tokenizer, lcp
from test_route_b_unified_kv import (
    CACHE,
    MTP,
    chat,
    make_bundle,
    ready,
    resident,
    submit,
)


def restore_files(directory, saved):
    for name, data in saved.items():
        (directory / name).write_bytes(data)


def main():
    build, mpi = Path(sys.argv[1]).resolve(), sys.argv[2]
    with tempfile.TemporaryDirectory(dir=build) as directory:
        root = Path(directory)
        subprocess.run(
            [build / "route_b_nvme_budget", root / "lru"], check=True
        )
        bundle, _, vocab = make_bundle(root, build)
        base = [
            mpi,
            "-n",
            "2",
            build / "buddy-pp-route-b-serve",
            "--serve",
            "--bundle",
            bundle,
            "--ranges",
            "0:2,2:4",
            "--wire",
            "f32",
            "--kv-context",
            "512",
            "--kv-evict",
            "h2o",
            "--kv-window",
            "64",
            "--kv-sink",
            "3",
        ]
        common = "abcde" * 16
        seed = ("seed", chat(common, "first"), 3)
        fork = ("fork", chat(common, "second"), 3)
        third = ("third", chat(common, "third"), 3)
        flags = [*CACHE, "--prefix-cache-native-prefill"]
        for dtype in ("f32", "f16", "q8_0"):
            command = [*base, "--kv-dtype", dtype]
            directory = root / dtype
            disk = [
                *flags,
                "--prefix-cache-dir",
                directory,
                "--prefix-cache-disk-mb",
                "4",
            ]
            raw = root / f"raw-{dtype}"
            with resident(command, 1, flags, raw) as oracle:
                ready(oracle, 1)
                ref = submit(oracle, [fork])["fork"][2]
            expected = raw.with_suffix(".slot0").read_bytes()
            assert len(expected) == len(ref) * 4 * vocab
            with resident(command, 1, disk) as writer:
                ready(writer, 1)
                assert submit(writer, [seed])["seed"][0]["cached_tokens"] == 0

            saved = {p.name: p.read_bytes() for p in directory.iterdir()}
            assert len(saved) == 2, list(saved)
            for name, data in saved.items():
                assert len(name) == 69 and name.endswith(".bpkv")
                int(name[:64], 16)
                assert data[:4] == b"BPKV"
            with resident(command, 1, disk, raw) as reader:
                ready(reader, 1)
                event, _, ids = submit(reader, [fork])["fork"]
                assert event["cached_tokens"] == 64 and ids == ref, event
                assert raw.with_suffix(".slot0").read_bytes() == expected
                # No page remains on disk. A second branch can only hit after
                # the cold checkpoint was promoted into the new process's RAM.
                for p in directory.iterdir():
                    p.unlink()
                assert (
                    submit(reader, [third])["third"][0]["cached_tokens"] == 64
                )

            if dtype == "q8_0":
                for i, (name, data) in enumerate(saved.items()):
                    # Cover both root and downstream-rank failures.
                    for damage in ("truncate", "checksum"):
                        restore_files(directory, saved)
                        path = directory / name
                        if damage == "truncate":
                            path.write_bytes(data[: len(data) // 2])
                        else:
                            path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                        with resident(command, 1, disk, raw) as reader:
                            ready(reader, 1)
                            event, _, ids = submit(reader, [fork])["fork"]
                            assert event["cached_tokens"] == 0 and ids == ref, (
                                i,
                                damage,
                                event,
                            )
                        assert (
                            raw.with_suffix(".slot0").read_bytes() == expected
                        )

                # Use correctly named q8_0 paths with incompatible f16 headers.
                # Both candidates must miss even if an operator renames files.
                f16_files = list((root / "f16").glob("*.bpkv"))
                assert len(f16_files) == len(saved)
                for name, other in zip(saved, f16_files):
                    shutil.copyfile(other, directory / name)
                with resident(command, 1, disk, raw) as reader:
                    ready(reader, 1)
                    event, _, ids = submit(reader, [fork])["fork"]
                    assert event["cached_tokens"] == 0 and ids == ref, event
                assert raw.with_suffix(".slot0").read_bytes() == expected
            restore_files(directory, saved)
            print(
                f"{dtype}: restored 64 tokens after restart; byte-identical logits and token IDs",
                flush=True,
            )

        # A speculative checkpoint after 64 rows also depends on token 65.
        # The correct shifted ID restores predictor state after restart; a
        # divergence at exactly that ID must force a complete recomputation.
        command = [*base, "--kv-dtype", "q8_0", *MTP]
        common = "a" * 56
        initial = ("initial", chat(common + "x" * 20, "first"), 4)
        shared = ("shared", chat(common + "x" * 20, "second"), 4)
        changed = ("changed", chat(common + "z" * 20, "second"), 4)
        encoder = Tokenizer(root)
        assert lcp(encoder.chat(initial[1]), encoder.chat(changed[1])) == 64
        disk = [*flags, "--prefix-cache-dir", root / "predictor"]
        with resident(command, 1, disk) as writer:
            ready(writer, 1)
            assert submit(writer, [initial])["initial"][0]["cached_tokens"] == 0
        for request, expected_hit in ((shared, 64), (changed, 0)):
            with resident(command, 1, flags) as oracle:
                ready(oracle, 1)
                expected = submit(oracle, [request])[request[0]][2]
            with resident(command, 1, disk) as reader:
                ready(reader, 1)
                event, _, ids = submit(reader, [request])[request[0]]
                assert (
                    event["cached_tokens"] == expected_hit and ids == expected
                ), event
        print(
            "q8_0 shifted MTP boundary: 64-row hit and token-65 divergence miss",
            flush=True,
        )


if __name__ == "__main__":
    main()
