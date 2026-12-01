"""Compare exact three-turn histories across dual-rank release, cold and warm PP."""

import argparse
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace


def lcp(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def initial(tokenizer):
    system = {
        "role": "system",
        "content": "Summarize measurements accurately in a short sentence.",
    }
    user = {"role": "user", "content": "What should we measure first?"}
    chat = {"messages": [system, user], "enable_thinking": False}
    # Count with the release BPE, including template tokens.
    index = 1
    while len(tokenizer.chat(chat)) < 235:
        system["content"] += (
            f" Record {index} lists a pressure reading, its timestamp, the instrument "
            "identifier and the temperature measured during calibration."
        )
        index += 1
    assert 200 <= len(tokenizer.chat(chat)) <= 350
    return chat


def followup(tokenizer, previous, ids, text, turn):
    question = (
        "Explain the calibration error."
        if turn == 1
        else "Explain how you would verify that conclusion."
    )
    prior = tokenizer.chat(previous) + ids
    # Qwen chat templates may strip the previous reasoning span. Choose the
    # standard assistant representation that preserves the most actual IDs.
    chats = []
    for assistant in (
        {"content": text},
        {"content": text, "reasoning_content": ""},
    ):
        for preserve in (False, True):
            chat = {
                "messages": [
                    *previous["messages"],
                    {"role": "assistant", **assistant},
                    {"role": "user", "content": question},
                ],
                "enable_thinking": False,
                "preserve_thinking": preserve,
            }
            chats.append(chat)
    chat = max(chats, key=lambda c: lcp(prior, tokenizer.chat(c)))
    # Set the size of the added user turn, including its template overhead.
    last = chat["messages"][-1]
    while len(tokenizer.chat(chat)) - lcp(prior, tokenizer.chat(chat)) < 32:
        last["content"] += (
            " Give one concrete example and describe the relevant units."
        )
    return chat


class MemorySamples:
    def __init__(self, engine):
        self.engine = engine
        self.stop = threading.Event()
        self.samples = 0
        self.peaks = {}
        self.failure = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def sample(self):
        rows = self.engine.memory()
        if len(rows) != 2:
            raise RuntimeError(f"expected two ranks, observed {rows}")
        for row in rows:
            rank = row["rank"]
            peak = self.peaks.setdefault(
                rank, {"VmHWM_kib": 0, "VmSwap_kib": 0}
            )
            for field in peak:
                if field not in row:
                    raise RuntimeError(
                        f"failed to sample rank {rank} {field}: {row}"
                    )
                peak[field] = max(peak[field], row[field])
        self.samples += 1

    def _run(self):
        try:
            while not self.stop.wait(1.0):
                self.sample()
        except Exception as error:
            self.failure = error

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        if self.failure:
            raise self.failure
        self.sample()


def request(engine, chat, limit):
    events = engine.submit("prefix-benchmark", chat, limit)
    tokens = []
    while True:
        event = events.get(timeout=1200)
        kind = event["event"]
        if kind == "error":
            raise RuntimeError(event)
        if kind == "accepted":
            accepted = event
        elif kind == "token":
            if not tokens:
                ttft = event["ttft_us"]
            tokens.append(event["token_id"])
        elif kind == "done":
            return {
                "prompt_tokens": accepted["prompt_tokens"],
                "cached_tokens": accepted.get("cached_tokens", 0),
                "ttft_us": ttft,
                "token_ids": tokens,
                "reason": event["reason"],
            }


def run(args):
    root = args.release.resolve()
    sys.path.insert(0, str((args.gateway_dir or root).resolve()))
    from qwen_bpe import Tokenizer
    from server import Engine, TokenDecoder, mpi_command, read_vocab

    manifest = json.loads((root / "route-b.json").read_bytes())
    tokenizer = Tokenizer(root)
    vocab = read_vocab(root / manifest["vocab_file"])
    stop = {manifest["eos_id"], *manifest["stop_token_ids"]}
    hosts = (
        os.environ.get("K3_HOSTS") or (root / "k3-hosts").read_text().strip()
    )
    mpiexec = (
        os.environ.get("MPIEXEC") or (root / "mpiexec.path").read_text().strip()
    )
    if len(hosts.split(",")) != 2:
        raise ValueError("two comma-separated hosts required")
    os.environ["PATH"] = str(Path(mpiexec).parent) + ":" + os.environ["PATH"]
    launch = SimpleNamespace(
        mpiexec=mpiexec,
        hosts=hosts,
        library_dir=[],
        bundle=root / "route-b.json",
        vlen_probe=str(root / "vlen"),
    )
    cases = {
        "release": [],
        "cold": ["--prefix-cache", "--prefix-cache-max-mb", "1"],
        "warm": ["--prefix-cache", "--prefix-cache-max-mb", str(args.cache_mb)],
        "native-warm": [
            "--prefix-cache",
            "--prefix-cache-native-prefill",
            "--prefix-cache-max-mb",
            str(args.cache_mb),
        ],
    }
    plan = [initial(tokenizer)]
    result = {
        "model": manifest["model_id"],
        "bundle_id": manifest["bundle_id"],
        "wire": args.wire,
        "ranges": args.ranges,
        "cache_mb": args.cache_mb,
        "hosts": hosts.split(","),
        "plan": plan,
        "runs": [],
    }
    reference = {}
    canonical = {}
    issues = []

    def save():
        target = args.output.with_suffix(".tmp")
        target.write_text(
            json.dumps(result | {"issues": issues}, indent=2) + "\n"
        )
        target.replace(args.output)

    for rep in range(args.repetitions):
        for mode in cases if rep % 2 == 0 else reversed(cases):
            binary = args.release_binary if mode == "release" else args.binary
            launch.binary = str((binary or root / "rank-27b").resolve())
            cmd = mpi_command(launch) + [
                "--bundle",
                str(launch.bundle),
                "--ranges",
                args.ranges,
                "--wire",
                args.wire,
                "--serve",
                "--slots",
                "1",
                *cases[mode],
            ]
            record = {
                "repetition": rep + 1,
                "mode": mode,
                "argv": cmd,
                "turns": [],
            }
            result["runs"].append(record)
            engine = Engine(cmd, launch)
            try:
                if not engine.ready.wait(900) or engine.info is None:
                    raise RuntimeError("MPI ranks did not become ready")
                with MemorySamples(engine) as memory:
                    for turn in range(3):
                        chat = plan[turn]
                        observed = request(engine, chat, args.new_tokens)
                        actual_ids = tokenizer.chat(chat)
                        if len(actual_ids) != observed["prompt_tokens"]:
                            issues.append(
                                f"{mode} turn {turn + 1}: tokenizer count mismatch"
                            )
                        observed["prefilled_tokens"] = (
                            len(actual_ids) - observed["cached_tokens"]
                        )
                        ids = observed["token_ids"]
                        ref = reference.setdefault(turn, ids)
                        diff = abs(len(ref) - len(ids)) + sum(
                            a != b for a, b in zip(ref, ids)
                        )
                        observed["release_token_diff"] = diff
                        if mode == "cold":
                            canonical[turn] = ids
                        if mode == "warm":
                            ref_cold = canonical[turn]
                            observed["canonical_cold_token_diff"] = abs(
                                len(ids) - len(ref_cold)
                            ) + sum(a != b for a, b in zip(ids, ref_cold))
                            if observed["canonical_cold_token_diff"]:
                                issues.append(
                                    f"warm turn {turn + 1}: canonical cold token mismatch"
                                )
                        if diff:
                            issues.append(
                                f"{mode} turn {turn + 1}: {diff} different token IDs"
                            )
                        max_suffix = 60 + (
                            manifest["prefill_chunk"] - 1
                            if mode == "native-warm"
                            else 0
                        )
                        if mode in ("release", "cold") or turn == 0:
                            if observed["cached_tokens"]:
                                issues.append(
                                    f"{mode} turn {turn + 1}: expected a cold request"
                                )
                        elif not (
                            observed["cached_tokens"]
                            and 30 <= observed["prefilled_tokens"] <= max_suffix
                        ):
                            issues.append(
                                f"{mode} turn {turn + 1}: suffix outside [30,{max_suffix}] or no hit"
                            )
                        if turn < 2 and len(plan) == turn + 1:
                            decoder = TokenDecoder(vocab, stop)
                            text = (
                                "".join(decoder.feed(i) for i in ids)
                                + decoder.finish()
                            )
                            plan.append(
                                followup(tokenizer, chat, ids, text, turn + 1)
                            )
                        record["turns"].append(observed)
                        print(
                            json.dumps(
                                dict(mode=mode, turn=turn + 1, **observed)
                            ),
                            flush=True,
                        )
                        save()
                record["rank_peaks_kib"] = memory.peaks
                record["memory_samples"] = memory.samples
                for rank, peak in memory.peaks.items():
                    if peak["VmSwap_kib"]:
                        issues.append(
                            f"{mode} rank {rank}: observed swap {peak['VmSwap_kib']} KiB"
                        )
            finally:
                rc = engine.close(120)
                record["mpi_exit"] = rc
                save()
                if rc:
                    raise RuntimeError(f"{mode} MPI exited {rc}")
    result["paired_ttft"] = []
    for rep in range(args.repetitions):
        runs = {
            r["mode"]: r["turns"]
            for r in result["runs"]
            if r["repetition"] == rep + 1
        }
        for turn in range(3):
            times = {
                mode: turns[turn]["ttft_us"] for mode, turns in runs.items()
            }
            result["paired_ttft"].append(
                {
                    "repetition": rep + 1,
                    "turn": turn + 1,
                    "ttft_us": times,
                    "canonical_cold_over_warm": times["cold"] / times["warm"],
                    "release_over_native_warm": times["release"]
                    / times["native-warm"],
                }
            )
    save()
    if issues:
        raise RuntimeError("; ".join(issues))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument(
        "--binary",
        type=Path,
        help="candidate rank wrapper, present on both boards",
    )
    parser.add_argument(
        "--release-binary",
        type=Path,
        help="baseline wrapper; defaults to release/rank-27b",
    )
    parser.add_argument(
        "--gateway-dir",
        type=Path,
        help="directory of updated server.py and qwen_bpe.py",
    )
    parser.add_argument("--wire", choices=["f32", "f16"], default="f32")
    parser.add_argument("--ranges", default="0:20,20:64")
    parser.add_argument("--cache-mb", type=int, default=512)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if min(args.repetitions, args.new_tokens, args.cache_mb) < 1:
        parser.error("repetitions, new-tokens and cache-mb must be positive")
    run(args)
