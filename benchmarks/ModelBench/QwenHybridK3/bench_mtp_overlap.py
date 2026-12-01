#!/usr/bin/env python3
"""Compare warm PP MTP K=2 on one slot and two concurrent resident slots."""

import argparse
import contextlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

PROMPTS = {
    "A": "Explain how virtual memory keeps processes isolated. Give an example.",
    "B": "Write a Python function that merges two sorted lists and explain it.",
}


def save(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def group(engine, names, limit, phase, prompts):
    start_ns = time.monotonic_ns()
    queues = {
        name: engine.submit(f"{phase}-{name}", prompts[name], limit)
        for name in names
    }
    records = {}
    for name, channel in queues.items():
        events = []
        while True:
            event = channel.get(timeout=900)
            events.append(event)
            if event["event"] == "error":
                raise RuntimeError(event)
            if event["event"] == "done":
                break
        accepted = [e for e in events if e["event"] == "accepted"]
        toks = [e for e in events if e["event"] == "token"]
        if len(accepted) != 1 or not toks or not toks[0]["is_prefill"]:
            raise ValueError(f"missing admission/prefill for {name}")
        if any(
            e["step"] != i
            or e["is_prefill"] != (i == 0)
            or e["slot"] != accepted[0]["slot"]
            for i, e in enumerate(toks)
        ):
            raise ValueError(f"invalid token stream for {name}")
        if len(toks) - 1 != event["decode_steps"]:
            raise ValueError(f"decode count mismatch for {name}")
        records[name] = {
            "prompt": prompts[name],
            "accepted": accepted[0],
            "first_token_us": toks[0]["ts_us"],
            "ttft_us": toks[0]["ttft_us"],
            "token_ids": [e["token_id"] for e in toks],
            "token_ts_us": [e["ts_us"] for e in toks],
            "done": event,
        }
    end_ns = time.monotonic_ns()
    if len(names) > 1:
        slots = {entry["accepted"]["slot"] for entry in records.values()}
        if len(slots) != len(names):
            raise ValueError("requests did not occupy distinct slots")

    # All ts_us values come from the same rank-0 process. Exclude any decode
    # emitted before the second request's prefill and report the excluded count.
    start_us = max(entry["first_token_us"] for entry in records.values())
    end_us = max(entry["done"]["ts_us"] for entry in records.values())
    decode = [
        ts for entry in records.values() for ts in entry["token_ts_us"][1:]
    ]
    count = sum(ts >= start_us for ts in decode)
    return {
        "requests": records,
        "decode_window_start_us": start_us,
        "decode_window_end_us": end_us,
        "decode_wall_us": end_us - start_us,
        "decode_tokens": count,
        "decode_tokens_before_window": len(decode) - count,
        "all_tokens": len(decode) + len(records),
        "end_to_end_wall_us": (end_ns - start_ns) / 1000,
    }


# Send this sampler over one SSH connection. Read the rank start time before
# and after /proc/status so that PID reuse can never supply a replacement row.
SWAP_SAMPLER = """import json, sys, time
from pathlib import Path
pid = int(sys.argv[1])
proc = Path(f"/proc/{pid}")
def identity():
    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    return fields[19] if fields[0] not in ("Z", "X") else None
birth = identity()
if not birth:
    raise RuntimeError(f"rank {pid} exited before sampling")
try:
    while identity() == birth:
        lines = (proc / "status").read_text().splitlines()
        swap = next(int(line.split()[1]) for line in lines if line.startswith("VmSwap:"))
        if identity() == birth:
            print(json.dumps(dict(pid=pid, start_ticks=birth, wall_s=time.time(),
                                  monotonic_s=time.monotonic(), VmSwap_kib=swap)),
                  flush=True)
        time.sleep(0.5)
except (FileNotFoundError, ProcessLookupError):
    pass
"""


def start_monitor(stack, host, rank, pid, path):
    cmd = ["python3", "-u", "-", str(pid)]
    if rank:
        cmd = [
            "ssh",
            "-oBatchMode=yes",
            "-oConnectTimeout=6",
            "-oServerAliveInterval=5",
            "-oServerAliveCountMax=2",
            "--",
            host,
            *cmd,
        ]
    with path.open("xb") as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log)

    def stop():
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    stack.callback(stop)
    with proc.stdin:
        proc.stdin.write(SWAP_SAMPLER.encode())
    return proc, path


def sample_counts(monitors):
    return [path.read_bytes().count(b"\n") for _, path in monitors]


def await_next_samples(monitors, counts):
    deadline = time.monotonic() + 15
    while True:
        for rank, (proc, _) in enumerate(monitors):
            if proc.poll() is not None:
                raise RuntimeError(
                    f"rank {rank} swap sampler exited {proc.returncode}"
                )
        current = sample_counts(monitors)
        if all(now > old for now, old in zip(current, counts)):
            return current
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"missing rank swap observation: {counts} -> {current}"
            )
        time.sleep(0.05)


def swap_summary(monitors, before, after, hosts, pids):
    result = []
    for rank, (_, path) in enumerate(monitors):
        rows = [
            json.loads(line)
            for line in path.read_text().splitlines()[: after[rank]]
        ]
        if not rows or any(row["pid"] != pids[rank] for row in rows):
            raise ValueError(f"missing or mismatched swap sample in {path}")
        measured = rows[before[rank] - 1 :]
        result.append(
            {
                "rank": rank,
                "host": hosts[rank],
                "pid": pids[rank],
                "file": path.name,
                "unit": "KiB",
                "sample_period_s": 0.5,
                "samples": len(rows),
                "max_VmSwap_kib": max(r["VmSwap_kib"] for r in rows),
                "first_measured_sample_index": before[rank] - 1,
                "measured_samples": len(measured),
                "measured_max_VmSwap_kib": max(
                    r["VmSwap_kib"] for r in measured
                ),
            }
        )
    return result


def run_case(args, launch, engine_class, mpi_command, run, mode, refs):
    label = f"k4-r{run:02d}-{mode}"
    if mode != "overlap" and args.baseline_binary:
        launch = SimpleNamespace(
            **{**vars(launch), "binary": str(args.baseline_binary.resolve())}
        )
    cmd = mpi_command(launch)
    idx = cmd.index("sh")
    cmd[idx:idx] = ["-env", "EXP16_LABEL", label]
    slots = 1 if mode == "single" else 2
    cmd += [
        "--bundle",
        str(launch.bundle),
        "--ranges",
        args.ranges,
        "--wire",
        args.wire,
        "--serve",
        "--slots",
        str(slots),
        "--spec-mode",
        "mtp",
        "--max-draft",
        "2",
    ]
    if args.unified_policy:
        cmd += ["--kv-dtype", "f16", "--kv-evict", args.unified_policy]
        if args.unified_policy != "none":
            cmd += ["--kv-window", "256", "--kv-sink", "4"]
    if mode == "overlap":
        cmd.append("--mtp-overlap")
        if args.unified_policy:
            cmd += [
                "--prefix-cache",
                "--prefix-cache-native-prefill",
                "--prefix-cache-max-mb",
                "512",
            ]
    groups = [["A"], ["B"]] if slots == 1 else [["A", "B"]]
    case = {
        "label": label,
        "mode": mode,
        "repetition": run,
        "command": cmd,
        "binary": launch.binary,
        "bundle_id": args.bundle_id,
        "requested_tokens_per_prompt": args.tokens,
        "wall_start_unix": time.time(),
        "decode_metric": (
            "rank-0 emitted decode tokens at or after the last prefill token "
            "through last done, divided by this group's elapsed wall time; "
            "sequential groups sum counts and durations"
        ),
        "end_to_end_metric": (
            "all generated tokens divided by client submit through final done "
            "time; sequential groups sum counts and durations"
        ),
        "warmup": [],
        "measured": [],
    }
    path = args.output / (label + ".json")
    if path.exists():
        raise FileExistsError(f"choose a fresh output directory: {path}")
    start = time.monotonic()
    engine = engine_class(cmd, launch)
    try:
        if not engine.ready.wait(900) or not engine.info:
            raise RuntimeError("ranks did not become ready")
        ready = engine.info
        if (ready["slots"], ready["ranges"], ready["wire"]) != (
            slots,
            args.ranges,
            args.wire,
        ) or len(ready["pids"]) != 2:
            raise ValueError(f"unexpected resident configuration: {ready}")
        case["launch_to_ready_s"] = time.monotonic() - start
        case["ready"] = ready
        save(path, case)
        hosts = launch.hosts.split(",")
        with contextlib.ExitStack() as stack:
            monitors = [
                start_monitor(
                    stack,
                    host,
                    rank,
                    pid,
                    args.output / f"{label}-rank{rank}-{pid}-swap.jsonl",
                )
                for rank, (host, pid) in enumerate(zip(hosts, ready["pids"]))
            ]
            await_next_samples(monitors, [0, 0])
            for names in groups:
                case["warmup"].append(
                    group(engine, names, 4, "warmup", args.prompts)
                )
                save(path, case)
            # Bracket the measured work with a fresh observation on BOTH ranks.
            before = await_next_samples(monitors, sample_counts(monitors))
            for names in groups:
                case["measured"].append(
                    group(engine, names, args.tokens, "measured", args.prompts)
                )
                save(path, case)
            after = await_next_samples(monitors, sample_counts(monitors))
            case["rank_swap"] = swap_summary(
                monitors, before, after, hosts, ready["pids"]
            )
            case["VmSwap_zero"] = all(
                r["max_VmSwap_kib"] == 0 for r in case["rank_swap"]
            )
            save(path, case)
        measured = case["measured"]
        counters = {
            key: sum(g[key] for g in measured)
            for key in (
                "decode_tokens",
                "decode_wall_us",
                "decode_tokens_before_window",
                "all_tokens",
                "end_to_end_wall_us",
            )
        }
        if not counters["decode_tokens"] or counters["decode_wall_us"] <= 0:
            raise RuntimeError("empty measured decode window")
        case["aggregate"] = {
            **counters,
            "decode_tok_s": counters["decode_tokens"]
            * 1e6
            / counters["decode_wall_us"],
            "end_to_end_tok_s": counters["all_tokens"]
            * 1e6
            / counters["end_to_end_wall_us"],
        }
        diff = {}
        for g in measured:
            for key, entry in g["requests"].items():
                if (
                    args.unified_policy
                    and mode == "overlap"
                    and entry["accepted"].get("cached_tokens", 0) <= 0
                ):
                    raise RuntimeError(f"missing warm prefix hit for {key}")
                ids = entry["token_ids"]
                ref = (
                    refs.setdefault(key, ids) if mode == "single" else refs[key]
                )
                diff[key] = sum(a != b for a, b in zip(ids, ref)) + abs(
                    len(ids) - len(ref)
                )
        case["token_diff_by_prompt"] = diff
        if any(diff.values()):
            raise RuntimeError(f"token IDs differ from single-slot: {diff}")
    except BaseException as exc:
        case["error"] = repr(exc)
        raise
    finally:
        try:
            case["mpi_exit"] = engine.close(120)
        finally:
            case["wall_end_unix"] = time.time()
            save(path, case)
    if case["mpi_exit"]:
        raise RuntimeError(f"{label} MPI exit {case['mpi_exit']}")
    print(
        label,
        json.dumps(case["aggregate"]),
        "peak_VmSwap_KiB",
        [r["max_VmSwap_kib"] for r in case["rank_swap"]],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument(
        "--binary",
        type=Path,
        required=True,
        help="candidate rank executable or wrapper",
    )
    parser.add_argument(
        "--baseline-binary",
        type=Path,
        help="rank executable for single and alternating (default: --binary)",
    )
    parser.add_argument("--mpiexec", type=Path, required=True)
    parser.add_argument(
        "--hosts", required=True, help="two comma-separated hosts"
    )
    parser.add_argument("--vlen-probe", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="output directory"
    )
    parser.add_argument("--wire", choices=("f32", "f16"), default="f32")
    parser.add_argument("--ranges", default="0:28,28:64")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument(
        "--unified-policy",
        choices=("none", "sink", "h2o"),
        help="Use f16 KV for all cases and verify prefix hits in overlap mode",
    )
    args = parser.parse_args()
    args.prompts = PROMPTS
    if args.unified_policy:
        if args.baseline_binary:
            parser.error("unified cases use the same executable for every mode")
        # Both prompts cross one 256-row page and a bounded eviction window.
        context = "A process has a private virtual address space. " * 35
        args.prompts = {k: context + v for k, v in PROMPTS.items()}
    hosts = args.hosts.split(",")
    if len(hosts) != 2 or not all(hosts) or hosts[0] == hosts[1]:
        parser.error("supply two distinct hosts in rank order")
    if args.tokens < 2 or args.repetitions < 1:
        parser.error("use at least 2 tokens and 1 repetition")
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.release.resolve()
    sys.path.insert(0, str(root))
    from server import Engine, mpi_command

    launch = SimpleNamespace(
        bundle=root / "route-b.json",
        binary=str(args.binary.resolve()),
        mpiexec=str(args.mpiexec.resolve()),
        hosts=args.hosts,
        vlen_probe=str(args.vlen_probe.resolve()),
        library_dir=[],
    )
    args.bundle_id = json.loads(launch.bundle.read_text())["bundle_id"]
    refs = {}
    for i in range(args.repetitions):
        paired = ["alternating", "overlap"]
        for mode in ["single", *(reversed(paired) if i % 2 else paired)]:
            run_case(args, launch, Engine, mpi_command, i + 1, mode, refs)


if __name__ == "__main__":
    main()
