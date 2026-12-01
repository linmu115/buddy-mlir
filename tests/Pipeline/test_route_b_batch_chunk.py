"""Exact single-slot oracles and scheduler/kernel observations on the JSONL API."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import suppress
from pathlib import Path
from unittest.mock import patch

from route_b_test_support import Resident
from test_route_b_unified_kv import CACHE, chat, make_bundle


def request(name, system, user, limit):
    return {
        "cmd": "submit",
        "req_id": name,
        "chat": chat(system, user),
        "max_new_tokens": limit,
    }


def run_server(
    base,
    root,
    slots,
    vocab,
    waves,
    flags=(),
    *,
    projection_trace=False,
    with_logits=True,
):
    root.mkdir()
    env = os.environ | {
        "BUDDY_PP_TRACE_SCHEDULER": "1",
    }
    if with_logits:
        env["BUDDY_PP_DUMP_LOGITS"] = str(root / "logits")
    if projection_trace:
        env["ROUTE_B_TEST_PROJECTIONS"] = str(root / "projections")
    with Resident(
        [*base, "--slots", str(slots), *flags], env, event_timeout=90
    ) as server:
        ready = server.until(lambda e: e["event"] == "ready")
        assert ready["slots"] == slots, ready
        for wave in waves:
            pending = {c["req_id"] for c in wave}
            # One flush enqueues more requests than slots before decoding.
            server.proc.stdin.write("".join(json.dumps(c) + "\n" for c in wave))
            server.proc.stdin.flush()
            while pending:
                event = server.until(lambda e: e["event"] in ("done", "error"))
                assert event["event"] == "done", event
                pending.remove(event["req_id"])
        events = server.log[:]

    # Split the real binary LM-head dumps on emitted events, including when a
    # slot is reused. Compare a SHA-256 of every complete fp32 vocabulary row.
    sources = {}
    output = defaultdict(list)
    try:
        for event in events:
            if event["event"] != "token":
                continue
            key, slot = event["req_id"], event["slot"]
            digest = None
            if with_logits:
                if slot not in sources:
                    sources[slot] = (root / f"logits.slot{slot}").open("rb")
                data = sources[slot].read(4 * vocab)
                assert len(data) == 4 * vocab, ("missing full logit row", event)
                digest = hashlib.sha256(data).digest()
            step = len(output[key])
            assert (event["step"], event["is_prefill"]) == (step, step == 0)
            output[key].append((event["token_id"], digest))
        for slot, src in sources.items():
            assert not src.read(1), ("extra logits", slot)
    finally:
        for source in sources.values():
            source.close()
    return dict(output), events


def widths(events):
    groups = Counter()
    for event in events:
        if event["event"] == "decode_batch":
            slots = event["slots"]
            assert len(set(slots)) == len(slots) == len(event["positions"]), (
                event
            )
            groups[len(slots)] += 1
    return groups


def verify_projections(path, groups):
    # Two GDN and two full-attention layers, then one LM head. Check every
    # actual multi-row call, independent of how many ranks own the layers.
    calls = Counter()
    for line in path.read_text().splitlines():
        role, name, width = line.split()
        calls[int(role), name, int(width)] += 1
    body = ["gateProj", "upProj", "downProj", "mixerOut"]
    expected = Counter()
    for width, count in groups.items():
        if width == 1:
            continue
        expected[3, "lmHead", width] = count
        for role, names in (
            (4, ["inProjQKV", "inProjZ", *body]),
            (5, ["qProj", "kProj", "vProj", *body]),
        ):
            for name in names:
                expected[role, name, width] = 2 * count
    assert expected and calls == expected, (calls - expected, expected - calls)


def check_batch(base, root, bundle, vocab, ranks):
    # First four must all decode, with different RoPE/KV cursors. A fifth
    # request waits for a freed slot while the others continue.
    requests = [
        request("long", "prefix", "ax" * 157, 12),
        request("short", "cut", "b" * 8, 2),
        request("third", "other", "bd" * 42, 7),
        request("fourth", "four", "ca" * 26, 9),
        request("reuse", "changed history", "cd" * 87, 5),
    ]
    reference, _ = run_server(
        base, root / "reference", 1, vocab, [[c] for c in requests]
    )
    assert len({rows[0][1] for rows in reference.values()}) > 1
    for batch in (2, 4):
        trial = root / f"batch{batch}"
        got, events = run_server(
            base,
            trial,
            batch,
            vocab,
            [requests],
            ["--decode-batch", str(batch)],
            projection_trace=True,
        )
        assert got == reference, ("tokens or full fp32 logits", ranks, batch)
        groups = widths(events)
        assert groups[batch] and max(groups) == batch, groups
        assert any(
            len(set(e["positions"])) == batch
            for e in events
            if e["event"] == "decode_batch"
        ), "no full batch with distinct absolute positions"
        verify_projections(trial / "projections", groups)
        order = [(e["event"], e.get("req_id")) for e in events]
        accept = {
            e["req_id"]: e["slot"] for e in events if e["event"] == "accepted"
        }
        assert accept["short"] == accept[requests[batch]["req_id"]], accept
        assert (
            order.index(("done", "short"))
            < order.index(("accepted", requests[batch]["req_id"]))
            < order.index(("done", "long"))
        ), order
        print(
            f"ranks={ranks} M={batch} groups={dict(groups)} slot reuse={accept}; "
            f"{sum(map(len, got.values()))} identical token IDs and full logit rows",
            flush=True,
        )

    # Make an actually sampled vocabulary ID an additional model stop token.
    # Derive the oracle by truncating the no-stop trajectory, including EOS.
    # Prefer a token first seen in decode so a batch must retire that lane.
    starts = {rows[0][0] for rows in reference.values()}
    later = [token for rows in reference.values() for token, _ in rows[1:]]
    stop = next((t for t in later if t not in starts), later[0])
    model = json.loads(bundle.read_text())
    model.pop("bundle_id")
    model["stop_token_ids"] = [stop]
    model["bundle_id"] = hashlib.sha256(
        json.dumps(model, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    eos_bundle = bundle.with_name(f"eos-{ranks}.json")
    eos_bundle.write_text(json.dumps(model))
    eos_base = [eos_bundle if item == bundle else item for item in base]
    actual, events = run_server(
        eos_base, root / "eos", 4, vocab, [requests], ["--decode-batch", "4"]
    )
    reasons = {e["req_id"]: e["reason"] for e in events if e["event"] == "done"}
    early = 0
    for key, rows in reference.items():
        length = next(
            (i + 1 for i, (t, _) in enumerate(rows) if t == stop), len(rows)
        )
        assert actual[key] == rows[:length], ("EOS", key, length)
        assert reasons[key] == (
            "eos" if rows[length - 1][0] == stop else "length"
        )
        early += length < len(rows)
    assert early, ("stop token did not terminate early", stop)
    print(
        f"ranks={ranks} EOS id={stop} retired {early} requests early",
        flush=True,
    )


def check_chunks(base, root, vocab, ranks, chunk, cache_mode, *, packed=False):
    # Repeated digits also yield long prompts with the W4 release BPE.
    common = "7" * 148 if packed else "abcde" * 56
    suffix = "3085" * 174 if packed else "cab1" * 459
    warmup = request("seed", common, "seed", 2)
    active = request("active", "in flight", "a" * 39, 14)
    # Cross multiple chunks and the page boundary; end on a partial P64.
    long = request("long-prefill", common, suffix, 5)
    mtp = cache_mode == "mtp-overlap"
    use_cache = cache_mode in ("canonical", "native")
    flags = list(CACHE) if use_cache else []
    spec = ["--spec-mode", "mtp", "--max-draft", "2"] if mtp else []
    if cache_mode == "native":
        flags.append("--prefix-cache-native-prefill")
    # Canonical prefix mode uses serial GDN recurrence, while native prefix
    # mode and cache-off retain the original P64 block shape.
    reference, ref_events = run_server(
        base,
        root / "reference",
        1,
        vocab,
        [[active], [long]],
        [*spec, *(CACHE if cache_mode == "canonical" else [])],
        with_logits=not mtp,
    )
    waves = [[warmup], [active, long]] if use_cache else [[active, long]]
    decoding = ["--mtp-overlap", *spec] if mtp else ["--decode-batch", "2"]
    got, events = run_server(
        base,
        root / "chunked",
        2,
        vocab,
        waves,
        [*flags, "--prefill-chunk", str(chunk), *decoding],
        with_logits=not mtp,
    )
    assert all(got[key] == rows for key, rows in reference.items()), (
        ranks,
        chunk,
        cache_mode,
        "token ID or fp32 logit mismatch",
    )
    if mtp:

        def counters(log):
            return {
                e["req_id"]: (
                    e["draft_depth_proposed"],
                    e["draft_depth_accepted"],
                    e["accepted_prefix_histogram"],
                )
                for e in log
                if e["event"] == "done"
            }

        assert counters(events) == counters(ref_events)
        assert all(
            sum(offer) > sum(accept)
            for offer, accept, _ in counters(events).values()
        )
    admission = next(
        e
        for e in events
        if e["event"] == "accepted" and e["req_id"] == long["req_id"]
    )
    cached = admission.get("cached_tokens", 0)
    assert bool(cached) == use_cache, admission
    if cache_mode == "native":
        assert cached % 64 == 0, admission
    if cache_mode == "canonical":
        assert cached % 64 != 0, admission
    chunks = [
        (i, e)
        for i, e in enumerate(events)
        if e["event"] == "prefill_chunk" and e["req_id"] == long["req_id"]
    ]
    assert len(chunks) >= 3, chunks
    end = cached
    for _, event in chunks:
        assert event["begin"] == end, (end, event)
        end = event["end"]
        assert 0 < end - event["begin"] <= chunk, event
    assert end == admission["prompt_tokens"], (chunks, admission)
    steps = []
    for (left, _), (right, _) in zip(chunks, chunks[1:]):
        progress = [
            (i, e["step"])
            for i, e in enumerate(events[left + 1 : right], left + 1)
            if e["event"] == "token"
            and e["req_id"] == "active"
            and not e["is_prefill"]
        ]
        assert progress, ("no streaming decode between chunks", left, right)
        steps.append(progress[0])
    print(
        f"ranks={ranks} chunk={chunk} cache={cache_mode} cached={cached} "
        f"prefill event#:[begin,end)={[(i, (e['begin'], e['end'])) for i, e in chunks]} "
        f"active token (event#,decode step)={steps}; "
        f"{sum(map(len, reference.values()))} identical "
        + ("IDs and speculative counters" if mtp else "IDs/full logit rows"),
        flush=True,
    )


def check_flags(build, bundle):
    import server as gateway

    common = ["--bundle", str(bundle), "--ranges", "0:4"]
    for arg, invalid in (("--decode-batch", "3"), ("--prefill-chunk", "128")):
        for program in (
            [build / "buddy-pp-route-b-serve", "--serve"],
            [sys.executable, Path(gateway.__file__)],
        ):
            p = subprocess.run(
                [*program, *common, arg, invalid],
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert p.returncode and arg in p.stderr, (program, p.stderr)
    # Capture the real gateway launcher's argv at its subprocess boundary.
    for options in ([], ["--decode-batch", "4", "--prefill-chunk", "512"]):
        with patch.object(sys, "argv", ["gateway", *common, *options]):
            args = gateway.parse_args()
        with (
            patch.object(gateway.signal, "signal"),
            patch.object(
                gateway, "Engine", side_effect=StopIteration
            ) as engine,
            suppress(StopIteration),
        ):
            gateway.main(args)
        argv = engine.call_args.args[0]
        for option, value in (
            ("--decode-batch", "4"),
            ("--prefill-chunk", "512"),
        ):
            if options:
                assert (
                    argv.count(option) == 1
                    and argv[argv.index(option) + 1] == value
                )
            else:
                assert option not in argv


def check_packed_w4(build, mpi, root, bundle):
    model = json.loads(bundle.read_text())
    assert model["variant"] == "w4g32"
    layers = model["total_layers"]
    requests = [
        request("r0", "zero", "123456789" * 3, 6),
        request("r1", "one", "2", 4),
        request("r2", "two", "345" * 4, 5),
        request("r3", "three", "4567" * 4, 5),
    ]
    for ranks in (1, 2):
        ranges = (
            f"0:{layers}"
            if ranks == 1
            else f"0:{layers // 2},{layers // 2}:{layers}"
        )
        launch = [] if ranks == 1 else [mpi, "-n", "2"]
        base = [
            *launch,
            build / "buddy-pp-route-b-serve",
            "--serve",
            "--bundle",
            bundle,
            "--ranges",
            ranges,
            "--wire",
            "f16" if ranks == 2 else "f32",
            "--kv-dtype",
            "f16",
            "--kv-evict",
            "h2o",
            "--kv-window",
            "17",
            "--kv-sink",
            "2",
        ]
        vocab = model["vocab_size"]
        ref, _ = run_server(
            base, root / f"w4-ref-{ranks}", 1, vocab, [[r] for r in requests]
        )
        for batch in (2, 4):
            got, events = run_server(
                base,
                root / f"w4-{ranks}-{batch}",
                4,
                vocab,
                [requests],
                ["--decode-batch", str(batch)],
            )
            assert got == ref, (
                "W4 full-vocab logits or tokens differ",
                ranks,
                batch,
            )
            groups = widths(events)
            assert groups[batch] and max(groups) == batch, groups
            print(
                f"W4 ranks={ranks} M={batch} groups={dict(groups)} "
                f"{sum(map(len, got.values()))} exact token IDs and full "
                f"{vocab}-float logit rows",
                flush=True,
            )
        if ranks == 2:
            work = root / "w4-prefix"
            work.mkdir()
            # Paged hybrid KVs expose absolute positions past the small
            # export shape without reallocating dense context-size buffers.
            check_chunks(
                [*base, "--kv-context", "1024"],
                work,
                vocab,
                ranks,
                256,
                "native",
                packed=True,
            )


def main():
    case, build, mpi, *extra = sys.argv[1:]
    build = Path(build).resolve()
    with tempfile.TemporaryDirectory(dir=build) as directory:
        root = Path(directory)
        if case == "BatchedDecodeW4":
            check_packed_w4(build, mpi, root, Path(extra[0]))
            return
        bundle, _, vocab = make_bundle(root, build)
        if case == "BatchedDecode":
            check_flags(build, bundle)
            trials = [(1, "h2o", 0, "off"), (2, "h2o", 0, "off")]
        elif case == "ChunkedPrefill":
            trials = [
                (1, "sink", 256, "off"),
                (2, "h2o", 512, "native"),
                (2, "sink", 256, "canonical"),
                (2, "h2o", 512, "mtp-overlap"),
            ]
        else:
            raise ValueError(case)
        for ranks, policy, chunk, cache in trials:
            work = root / f"{ranks}-{chunk}-{cache}"
            work.mkdir()
            launch = [mpi, "-n", "2"] if ranks == 2 else []
            base = [
                *launch,
                build / "buddy-pp-route-b-serve",
                "--serve",
                "--bundle",
                bundle,
                "--ranges",
                "0:2,2:4" if ranks == 2 else "0:4",
                "--wire",
                "f16" if ranks == 2 else "f32",
                "--kv-context",
                "2304",
                "--kv-window",
                "257",
                "--kv-sink",
                "3",
                "--kv-dtype",
                "f16",
                "--kv-evict",
                policy,
            ]
            if case == "BatchedDecode":
                check_batch(base, work, bundle, vocab, ranks)
            else:
                check_chunks(base, work, vocab, ranks, chunk, cache)


if __name__ == "__main__":
    main()
