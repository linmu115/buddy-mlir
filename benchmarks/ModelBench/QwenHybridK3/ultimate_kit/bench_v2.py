#!/usr/bin/env python3
"""Measure two PP ranks across an engine restart on recovered boards."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from bench_mtp_overlap import group, save
from server import Engine, mpi_command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    kit, release, bundle, cache = (
        path.resolve()
        for path in (args.kit, args.release, args.bundle, args.cache)
    )
    args.output.mkdir()
    launch = SimpleNamespace(
        bundle=bundle / "route-b.json",
        hosts=(release / "k3-hosts").read_text().strip(),
        mpiexec=(release / "mpiexec.path").read_text().strip(),
        binary=str(kit / "rank-ultimate"),
        vlen_probe=str(release / "vlen"),
        library_dir=[],
    )
    if len(launch.hosts.split(",")) != 2:
        raise ValueError("expected two PP hosts in rank order")
    prompts = {
        "A": "Memory pages are mapped independently. " * 78 + "Explain paging.",
        "B": "A scheduler assigns ready tasks to cores. " * 74
        + "Explain scheduling.",
    }
    storage = [
        "--prefix-cache-native-prefill",
        "--prefix-cache-dir",
        str(cache),
        "--prefix-cache-disk-mb",
        "4096",
        "--prefix-cache-max-mb",
        "1024",
    ]
    refs = {}
    for phase in ("reference", "cold", "restart"):
        sequential = phase == "reference"
        command = mpi_command(launch) + [
            "--bundle",
            str(launch.bundle),
            "--ranges",
            "0:28,28:64",
            "--serve",
            "--wire",
            "f16",
            "--kv-dtype",
            "q8_0",
            "--thp",
            "--pin-cores",
            "--spin-us",
            "50",
            "--use-tcm",
            "--slots",
            "1" if sequential else "2",
            "--decode-batch",
            "1" if sequential else "2",
            "--prefill-chunk",
            "0" if sequential else "256",
            *([] if sequential else storage),
        ]
        engine = Engine(command, launch)
        try:
            if (
                not engine.ready.wait(900)
                or not engine.info
                or len(engine.info["pids"]) != 2
            ):
                raise RuntimeError("two-rank engine did not become ready")
            waves = [("A",), ("B",)] if sequential else [("A", "B")]
            records = [
                group(engine, wave, 32, phase, prompts) for wave in waves
            ]
            save(
                args.output / f"{phase}.json",
                {
                    "command": command,
                    "ready": engine.info,
                    "waves": records,
                    "memory_after": engine.memory(),
                },
            )
            for result in records:
                for name, row in result["requests"].items():
                    if sequential:
                        refs[name] = row["token_ids"]
                    elif row["token_ids"] != refs[name]:
                        raise ValueError(f"{phase} {name}: greedy IDs differ")
                    else:
                        hit = row["accepted"]["cached_tokens"]
                        if (phase == "cold" and hit) or (
                            phase == "restart" and hit <= 0
                        ):
                            raise ValueError(
                                f"{phase} {name}: unexpected hit {hit}"
                            )
        finally:
            code = engine.close(120)
        if code:
            raise RuntimeError(f"{phase} engine exited with code {code}")


if __name__ == "__main__":
    main()
