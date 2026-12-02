"""Check the generated fp32 bundle's optional pool and TCM via the native CLI."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def physical_core_count(cpus):
    cores = set()
    for cpu in cpus:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = int((topology / "physical_package_id").read_text())
            core = int((topology / "core_id").read_text())
            if min(package, core) < 0:
                raise ValueError
            cores.add((package, core))
        except (OSError, ValueError):
            cores.add(("cpu", cpu))
    return len(cores)


def main():
    runner, bundle = map(Path, sys.argv[1:])
    manifest = json.loads(bundle.read_text())
    assert manifest["variant"] == "f32" and manifest["runtime_sha256"]
    cpus = os.sched_getaffinity(0)
    capacity = min(2, manifest["threads"])
    with tempfile.TemporaryDirectory(dir=runner.parent) as directory:
        targets = Path(directory) / "eval.json"
        raw = Path(directory) / "logits"
        targets.write_text(
            json.dumps({"prefix": [100, 101, 102], "targets": [103]})
        )
        env = os.environ | {
            "BUDDY_THREAD_POOL_THREADS": "2",
            "BUDDY_THREAD_POOL_PROFILE": "1",
            "BUDDY_PP_DUMP_LOGITS": str(raw),
        }
        for k in ("BJ47_USE_TCM", "BJ47_PIN_CORES", "BJ47_SPIN_US"):
            env.pop(k, None)
        reference = None
        for flags, team, pin, spin in (
            ([], 1, 0, 0),
            (["--pin-cores"], min(capacity, physical_core_count(cpus)), 1, 0),
            (["--spin-us", "50"], min(capacity, len(cpus)), 0, 50),
            (["--use-tcm"], 1, 0, 0),
        ):
            run = subprocess.run(
                [
                    runner,
                    "--bundle",
                    bundle,
                    "--kv-dtype",
                    "q8_0",
                    "--kv-eval",
                    targets,
                    "--total-tokens",
                    "5",
                    *flags,
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
            )
            assert run.returncode == 0, run.stderr
            record = re.search(
                r"\[BuddyThreadPool\] threads=(\d+) pin_cores=(\d+) spin_us=(\d+)",
                run.stderr,
            )
            assert record and tuple(map(int, record.groups())) == (
                team,
                pin,
                spin,
            ), run.stderr
            rows = [json.loads(line) for line in run.stdout.splitlines()]
            ids = next(row["token_ids"] for row in rows if "token_ids" in row)
            logits = raw.read_bytes()
            assert (
                len(ids) == 3 and len(logits) == 3 * manifest["vocab_size"] * 4
            )
            if reference is None:
                reference = (ids, logits)
            assert reference == (ids, logits), flags
            print(
                f"flags={flags} threads={team} ids={ids} identical_logits={len(logits) // 4}"
            )


if __name__ == "__main__":
    main()
