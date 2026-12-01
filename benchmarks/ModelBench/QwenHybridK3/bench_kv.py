"""Paired dual-rank KV decode and teacher-forced quality benchmark."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def read_inputs(bundle, corpus, anchor, labels):
    # Import the exact tokenizer code/merge table shipped with this bundle.
    sys.path.insert(0, str(bundle.parent))
    from qwen_bpe import Tokenizer, byte_alphabet

    tok = Tokenizer(bundle.parent)
    raw = corpus.read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    chapter = "CHAPTER I. Down the Rabbit-Hole"
    if chapter in text:
        text = text[text.index(chapter) :]
    ids = tok.encode(text)
    if len(ids) < anchor + labels:
        raise ValueError("corpus is too short for paired test windows")
    alphabet = {ch: b for b, ch in byte_alphabet().items()}
    vocab = {i: bytes(alphabet[c] for c in w) for w, i in tok.vocab.items()}
    vocab.update({i: w.encode() for w, i in tok.added.items()})

    def decode(tokens):
        return b"".join(vocab[i] for i in tokens).decode("utf-8", "replace")

    assets = (
        bundle,
        *(
            bundle.parent / name
            for name in ("tokenizer.json", "qwen_bpe.py", "unicode.json")
        ),
    )
    return (
        ids,
        decode,
        {
            "corpus_file": corpus.name,
            "corpus_sha256": digest(raw),
            "anchor_token": anchor,
            "asset_sha256": {p.name: digest(p.read_bytes()) for p in assets},
        },
    )


def observations(stderr, starts, measured, prefix):
    echoed = re.search(r"pp_prompt ids=(\[[0-9,]+\])", stderr)
    if not echoed or json.loads(echoed[1]) != prefix:
        raise ValueError(
            "observed prompt does not match the tokenizer's exact prefix"
        )
    memory, sample_swap, scans, page_bytes = {}, {}, {}, {}
    for match in re.finditer(
        r"pp_memory rank=(\d+) (VmHWM|VmSwap):\s*(\d+) kB", stderr
    ):
        rank, key, value = match.groups()
        memory.setdefault(int(rank), {})[key] = int(value)
    records = re.finditer(
        r"pp_kv start=(\d+) pos=(\d+) rows=(\d+) phase=(\w+) scan_ns=(\d+) "
        r"page_bytes=(\d+) vm_swap_kib=(-?\d+)",
        stderr,
    )
    for m in records:
        start, pos, rows, phase, nanos, size, swap = m.groups()
        start, pos, size, swap = map(int, (start, pos, size, swap))
        if start not in starts or swap < 0:
            raise ValueError("invalid per-stage memory observation")
        rank = starts.index(start)
        sample_swap[rank] = max(sample_swap.get(rank, 0), swap)
        page_bytes[rank] = max(page_bytes.get(rank, 0), size)
        if phase == "decode" and pos in measured:
            key = (rank, pos)
            if rows != "1" or key in scans:
                raise ValueError(
                    "duplicate or non-decode attention observation"
                )
            scans[key] = int(nanos)
    for rank in (0, 1):
        if (
            set(memory.get(rank, {})) != {"VmHWM", "VmSwap"}
            or rank not in sample_swap
        ):
            raise ValueError(f"missing memory receipts for rank {rank}")
        memory[rank]["max_observed_swap_kib"] = max(
            sample_swap[rank], memory[rank]["VmSwap"]
        )
        memory[rank]["peak_kv_page_bytes"] = page_bytes[rank]
        if memory[rank]["VmHWM"] <= 0:
            raise ValueError("invalid peak RSS")
    elapsed = sum(scans[rank, pos] for rank in (0, 1) for pos in measured)
    if elapsed <= 0:
        raise ValueError("missing Full-Attention scan timing")
    return elapsed / (len(measured) * 1e6), memory


def run_case(args, name, kv_flags, rep, prefix, targets, metadata, decode):
    n = len(prefix)
    stem = args.output / f"{n}-{name}-r{rep}"
    case = {"prefix": prefix, "targets": targets}
    case_path = stem.with_suffix(".input.json").resolve()
    total = n + len(targets) + args.greedy - 1
    chunk = metadata["prefill_chunk"]
    context = ((total + chunk - 1) // chunk) * chunk
    argv = [
        *args.launcher,
        "--bundle",
        str(args.bundle),
        "--ranges",
        args.ranges,
        "--wire",
        args.wire,
        "--kv-context",
        str(context),
        "--total-tokens",
        str(total),
        "--kv-eval",
        str(case_path),
        *kv_flags,
    ]
    identity = dict(
        metadata, case_sha256=digest(json.dumps(case).encode()), argv=argv
    )
    receipt = stem.with_suffix(".json")
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["identity"] != identity:
            raise ValueError(f"refusing to reuse a different case at {receipt}")
        return old
    dump(case_path, case)
    print(f"Running {stem.name}", flush=True)
    stdout = stem.with_suffix(".stdout")
    stderr = stem.with_suffix(".stderr")
    env = dict(os.environ, BUDDY_KV_TIMING="1", BUDDY_PP_OBSERVE="1")
    with stdout.open("w") as out, stderr.open("w") as err:
        subprocess.run(argv, env=env, stdout=out, stderr=err, check=True)
    output = [
        json.loads(line)
        for line in stdout.read_text().splitlines()
        if line.startswith("{")
    ]
    (generated,) = [j for j in output if "token_ids" in j]
    (scores,) = [j for j in output if j.get("kv_eval")]
    ids = generated["token_ids"]
    greedy = ids[len(targets) :]
    if (
        generated["prompt_tokens"] != n
        or ids[: len(targets)] != targets
        or scores["target_tokens"] != len(targets)
        or scores["greedy_tokens"] != len(greedy)
        or len(greedy) < 2
        or scores["greedy_decode_seconds"] <= 0
        or not math.isfinite(scores["perplexity"])
        or scores["perplexity"] < 1
    ):
        raise ValueError(
            f"incomplete quality or throughput data for {stem.name}"
        )
    # First greedy token follows the last teacher token. Count subsequent
    # decode frames only, matching the rank-last wall clock exactly.
    measured = range(n + len(targets), n + len(targets) + len(greedy) - 1)
    starts = [int(piece.split(":")[0]) for piece in args.ranges.split(",")]
    attention, memory = observations(
        stderr.read_text(), starts, measured, prefix
    )
    result = dict(
        identity=identity,
        mode=name,
        repetition=rep,
        prompt_tokens=n,
        measured_positions=[measured.start, measured.stop - 1],
        attention_ms_per_token=attention,
        rank_memory_kib=memory,
        decode_tokens_per_second=len(measured)
        / scores["greedy_decode_seconds"],
        greedy_ids=greedy,
        greedy_text=decode(greedy),
        conditioning_tail=decode((prefix + targets)[-100:]),
        held_out_text=decode(targets),
        **scores,
    )
    dump(receipt, result)
    print(f"Saved {receipt}", flush=True)
    if any(m["max_observed_swap_kib"] != 0 for m in memory.values()):
        raise RuntimeError(f"observed nonzero VmSwap in {receipt}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True, type=Path)
    p.add_argument("--corpus", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--contexts", nargs="+", type=int, default=[1024, 4096, 8192]
    )
    p.add_argument("--anchor", type=int, default=8192)
    p.add_argument("--labels", type=int, default=32)
    p.add_argument("--greedy", type=int, default=17)
    p.add_argument("--repetitions", type=int, default=2)
    p.add_argument("--include-sink", action="store_true")
    p.add_argument("--wire", choices=["f16", "f32"], default="f16")
    p.add_argument("--ranges", default="0:20,20:64")
    p.add_argument(
        "launcher",
        nargs=argparse.REMAINDER,
        help="-- followed by the configured two-rank MPI launch prefix (through the runner)",
    )
    args = p.parse_args()
    args.launcher = (
        args.launcher[1:] if args.launcher[:1] == ["--"] else args.launcher
    )
    if (
        not args.launcher
        or min(args.contexts) < 1
        or max(args.contexts) > args.anchor
        or args.labels < 1
        or args.greedy < 2
        or args.repetitions < 1
        or len(args.ranges.split(",")) != 2
    ):
        p.error(
            "expected valid context windows, quality/decode counts and a two-rank launcher"
        )
    args.bundle = args.bundle.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    ids, decode, metadata = read_inputs(
        args.bundle, args.corpus, args.anchor, args.labels
    )
    metadata["prefill_chunk"] = json.loads(args.bundle.read_text())[
        "prefill_chunk"
    ]
    modes = [("f32", ["--kv-dtype", "f32"]), ("f16", ["--kv-dtype", "f16"])]
    for evict in ["sink", "h2o"] if args.include_sink else ["h2o"]:
        modes.append(
            (
                f"f16-{evict}",
                [
                    "--kv-dtype",
                    "f16",
                    "--kv-evict",
                    evict,
                    "--kv-window",
                    "1024",
                    "--kv-sink",
                    "4",
                ],
            )
        )
    targets = ids[args.anchor : args.anchor + args.labels]
    results = []
    for rep in range(1, args.repetitions + 1):
        for n in args.contexts:
            prefix = ids[args.anchor - n : args.anchor]
            for name, flags in modes if rep % 2 else reversed(modes):
                result = run_case(
                    args, name, flags, rep, prefix, targets, metadata, decode
                )
                if any(
                    m["max_observed_swap_kib"]
                    for m in result["rank_memory_kib"].values()
                ):
                    raise RuntimeError("nonzero VmSwap in measurement")
                results.append(result)
    dump(args.output / "results.json", results)


if __name__ == "__main__":
    main()
