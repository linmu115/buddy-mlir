"""Exercise the public two-rank runner across prefix, paging and MTP boundaries."""

import hashlib
import json
import os
import select
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from route_b_prefix_cases import Tokenizer, chat_assets, digest
from route_b_test_support import Resident
from test_route_b_overlap_state import fixture

CACHE = ["--prefix-cache", "--prefix-cache-max-entries", "32"]
MTP = ["--spec-mode", "mtp", "--max-draft", "2"]


def chat(system, user):
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    }


def followup(seed, ids, user):
    return {
        "messages": [
            *seed["messages"],
            {"role": "assistant", "content": "".join(map(chr, ids))},
            {"role": "user", "content": user},
        ]
    }


def make_bundle(root, build):
    path = fixture(root, build)
    model = json.loads(path.read_text())
    del model["bundle_id"]
    model["tokenizer_assets"] = chat_assets(root, True)
    model["vocab_file"] = "chat-vocab.txt"
    model["vocab_sha256"] = digest(root / model["vocab_file"])

    def save(target, manifest):
        canonical = json.dumps(
            manifest, sort_keys=True, separators=(",", ":")
        ).encode()
        target.write_text(
            json.dumps(
                manifest | {"bundle_id": hashlib.sha256(canonical).hexdigest()}
            )
        )

    save(path, model)
    # Reuse the exact full-attention kernels and weights in a second manifest
    # containing one attention layer per rank and no GDN layers.
    attention_path = root / "attention-only.json"
    weights = [
        entry | {"global_layer_id": entry["global_layer_id"] // 2}
        if entry["owner"] == "full_attn"
        else entry
        for entry in model["weights"]
        if entry["owner"] != "gdn"
    ]
    save(
        attention_path,
        model
        | {
            "model_id": "all-full-attention-fixture",
            "total_layers": 2,
            "layer_types": ["full_attn", "full_attn"],
            "templates": [
                k for k in model["templates"] if k["role"] != "gdn_layer"
            ],
            "weights": weights,
        },
    )
    return path, attention_path, model["vocab_size"]


def submit(server, requests):
    """Enqueue the pair in one pipe write, then drain every terminal event."""
    commands = [
        {
            "cmd": "submit",
            "req_id": key,
            "chat": prompt,
            "max_new_tokens": limit,
        }
        for key, prompt, limit in requests
    ]
    start = len(server.log)
    server.proc.stdin.write("".join(json.dumps(c) + "\n" for c in commands))
    server.proc.stdin.flush()
    pending = {c["req_id"] for c in commands}
    while pending:
        event = server.until(lambda e: e["event"] in ("done", "error"))
        assert event["event"] == "done", event
        pending.remove(event["req_id"])
    events = server.log[start:]
    output = {}
    for key, _, limit in requests:
        (accepted,) = (
            e for e in events if e["event"] == "accepted" and e["req_id"] == key
        )
        (done,) = (
            e for e in events if e["event"] == "done" and e["req_id"] == key
        )
        ids = [
            e["token_id"]
            for e in events
            if e["event"] == "token" and e["req_id"] == key
        ]
        assert len(ids) == limit, (key, ids, done)
        output[key] = (accepted, done, ids)
    if len(requests) == 2:
        assert len({r[0]["slot"] for r in output.values()}) == 2, events
        assert [
            e["event"] for e in events if e["event"] in ("accepted", "done")
        ][:2] == ["accepted", "accepted"], events
    return output


def resident(base, slots, flags, dump=None):
    env = os.environ.copy()
    if dump is not None:
        env["BUDDY_PP_DUMP_LOGITS"] = str(dump)
    return Resident(
        [*base, "--slots", str(slots), *flags], env, event_timeout=60
    )


def ready(server, slots):
    event = server.until(lambda e: e["event"] == "ready")
    assert len(event["pids"]) == 2 and event["slots"] == slots, event


def check_prefix(base, root, vocab):
    # 256 shared rows occupy an entire page. The branches overwrite live rows
    # after the 257th retained key, including the second page's first row.
    history = "abcde" * 52
    cases = [
        (f"fork-{i}", chat(history, text), 3)
        for i, text in enumerate(("aaaa", "bbbbbb", "cccccccc"))
    ]
    dumps = []
    with resident(
        base, 1, [*CACHE, "--prefix-cache-native-prefill"], root / "warm"
    ) as warm:
        ready(warm, 1)
        for i, request in enumerate(cases):
            key = request[0]
            event, _, ids = submit(warm, [request])[key]
            assert event["cached_tokens"] == (256 if i else 0), event
            with resident(base, 1, [], root / key) as cold:
                ready(cold, 1)
                assert submit(cold, [request])[key][2] == ids
            data = (root / (key + ".slot0")).read_bytes()
            assert len(data) == len(ids) * 4 * vocab, (key, len(data))
            dumps.append(data)
    assert (root / "warm.slot0").read_bytes() == b"".join(dumps), (
        "warm/cold fp32 logits differ"
    )
    assert len(set(dumps)) > 1, "degenerate fixture generated identical logits"


def sync(base, requests, speculation=MTP):
    results = {}
    with resident(base, 1, speculation) as cold:
        ready(cold, 1)
        for request in requests:
            results.update(submit(cold, [request]))
    return results


def parity(actual, expected, *, require_rejection=True):
    for key, (event, done, ids) in actual.items():
        oracle, counters, reference = expected[key]
        assert ids == reference, (key, ids, reference)
        assert event["prompt_tokens"] == oracle["prompt_tokens"], (
            key,
            event,
            oracle,
        )
        for field in (
            "mtp_proposed",
            "mtp_accepted",
            "accepted_prefix_histogram",
            "ngram_steps",
            "mtp_k_histogram",
        ):
            assert done[field] == counters[field], (
                key,
                field,
                done[field],
                counters[field],
            )
        if require_rejection:
            assert done["mtp_proposed"] > done["mtp_accepted"], (key, done)


def check_overlap(base, tokenizer):
    # The first three-row verification starts at absolute row 255. Its draft
    # enters the second page. Nonempty rejected suffixes also exercise eviction.
    left = chat("seed", "")
    left["messages"][1]["content"] = "a" * (255 - len(tokenizer.chat(left)))
    assert len(tokenizer.chat(left)) == 255
    pair = [("left", left, 13), ("right", chat("different", "ba" * 132), 8)]
    reference = sync(base, pair)
    with resident(base, 2, [*MTP, "--mtp-overlap"]) as server:
        ready(server, 2)
        parity(submit(server, pair), reference)


def check_gateway(base, pair, expected):
    # Exercise argument normalization at the real HTTP entry point. Sink is
    # implied by the window and MTP by --mtp-overlap.
    mpi, _, _, runner, _, *model_args = base
    if model_args[-1] == "sink":
        model_args = model_args[:-2]
    gateway = (
        Path(__file__).resolve().parents[2] / "tools/route_b_serve/server.py"
    )
    cmd = [
        sys.executable,
        gateway,
        "--ranks",
        "2",
        "--mpiexec",
        mpi,
        "--binary",
        runner,
        *model_args,
        "--slots",
        "2",
        "--mtp-overlap",
        "--max-draft",
        "2",
        *CACHE,
        "--port",
        "0",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as server:
        try:
            assert select.select([server.stdout], [], [], 60)[0], (
                "gateway startup timeout"
            )
            line = server.stdout.readline()
            assert line, "gateway exited before HTTP startup"
            event = json.loads(line)
            assert event["event"] == "http_ready" and event["slots"] == 2, event
            url = f"http://127.0.0.1:{event['port']}/v1/chat/completions"
            for i, (key, prompt, limit) in enumerate(pair):
                payload = dict(prompt, max_tokens=limit, route_b_metrics=True)
                request = Request(
                    url,
                    json.dumps(payload).encode(),
                    {"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=60) as response:
                    result = json.load(response)
                assert result["route_b"]["token_ids"] == expected[key][2], (
                    result
                )
                cached = result["usage"]["prompt_tokens_details"][
                    "cached_tokens"
                ]
                assert cached >= 256 if i else cached == 0, result
        finally:
            server.terminate()
            if server.wait(timeout=30):
                raise RuntimeError("gateway exited unsuccessfully")


def check_triple(base, tokenizer):
    common = "abcde" * 52
    first = chat(common, "one")
    pair = [("first", first, 9), ("second", chat(common, "second"), 6)]
    expected = sync(base, pair)
    check_gateway(base, pair, expected)
    with resident(
        base,
        2,
        [*MTP, "--mtp-overlap", *CACHE, "--prefix-cache-native-prefill"],
    ) as server:
        ready(server, 2)
        native = submit(server, pair)
        parity(native, expected)
        assert native["first"][0]["cached_tokens"] == 0
        assert native["second"][0]["cached_tokens"] == 256, native["second"][0]
    first_ids = expected["first"][2]
    history = tokenizer.chat(first) + first_ids
    changed = [*first_ids[:-1], 97 if first_ids[-1] != 97 else 98]
    forks = [
        ("verified", followup(first, first_ids, "more"), 7),
        ("last-id-diverges", followup(first, changed, "other"), 5),
    ]
    assert tokenizer.chat(forks[0][1])[: len(history)] == history
    assert (
        tokenizer.chat(forks[1][1])[: len(history)]
        == history[:-1] + changed[-1:]
    )
    expected.update(sync(base, forks))
    with resident(base, 2, ["--mtp-overlap", *CACHE, *MTP]) as server:
        ready(server, 2)
        # This fixture template renders a generation prompt for a missing
        # messages array. Prefix-boundary validation then rejects the chat.
        # Both slots must still be free for the following concurrent pair.
        server.send(cmd="submit", req_id="invalid", chat={}, max_new_tokens=2)
        rejected = server.until(lambda event: event["event"] == "error")
        assert rejected["req_id"] == "invalid", rejected
        initial = submit(server, pair)
        parity(initial, expected)
        assert initial["first"][0]["cached_tokens"] == 0
        assert initial["second"][0]["cached_tokens"] >= 256, initial["second"][
            0
        ]
        replay = submit(server, forks)
        parity(replay, expected)
        # The predictor uses a shifted token. A checkpoint after N backbone
        # rows must key N+1 IDs, including the correction seen by the predictor.
        assert replay["verified"][0]["cached_tokens"] == len(history) - 1, (
            replay["verified"][0]
        )
        assert (
            256
            <= replay["last-id-diverges"][0]["cached_tokens"]
            < len(history) - 1
        ), replay["last-id-diverges"][0]


def check_lookup_modes(base, tokenizer):
    # At the first sample, the prompt always contains the last three IDs
    # followed by "~". The head can only select a..z: the lookup is rejected.
    # After the correction, the next three-ID suffix has no occurrence. DSpark
    # must catch its predictor up from deferred hidden rows in the cold oracle.
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    planted = "a" * 220 + "".join("t\n" + c + "~," for c in alphabet)
    first = chat(planted, "one")
    short = chat(planted, "two")
    pair = [("lookup", first, 18), ("terminal", short, 1)]
    for mode in ("dspark", "ngram"):
        flags = ["--spec-mode", mode, "--max-draft", "2"]
        expected = sync(base, pair, flags)
        ids = expected["lookup"][2]
        history = tokenizer.chat(first) + ids[:1]
        assert history[-3:] == [ord("t"), 10, ids[0]]
        assert any(
            history[i : i + 4] == history[-3:] + [ord("~")]
            for i in range(len(history) - 3)
        )
        history.append(ids[1])
        assert not any(
            history[i : i + 3] == history[-3:] for i in range(len(history) - 3)
        )
        counters = expected["lookup"][1]
        assert counters["ngram_steps"] > 0, counters
        assert bool(sum(counters["mtp_k_histogram"])) == (mode == "dspark"), (
            counters
        )
        follow = (
            "continued",
            followup(short, expected["terminal"][2], "more"),
            6,
        )
        expected.update(sync(base, [follow], flags))
        with resident(base, 2, [*flags, "--mtp-overlap", *CACHE]) as server:
            ready(server, 2)
            actual = submit(server, pair)
            parity(actual, expected, require_rejection=False)
            assert actual["terminal"][0]["cached_tokens"] >= 256
            assert actual["terminal"][1]["decode_steps"] == 0
            resumed = submit(server, [follow])
            parity(resumed, expected, require_rejection=False)
            assert resumed["continued"][0]["cached_tokens"] == len(
                tokenizer.chat(short)
            )
        # In synchronous serving an exact repeat restores N-1 rows for the
        # final LM-head sample; a continuation restores all N prompt rows.
        with resident(base, 1, [*CACHE, *flags]) as server:
            ready(server, 1)
            terminal = pair[1]
            assert (
                submit(server, [terminal])["terminal"][0]["cached_tokens"] == 0
            )
            repeated = submit(server, [terminal])
            parity(repeated, expected, require_rejection=False)
            assert (
                repeated["terminal"][0]["cached_tokens"]
                == len(tokenizer.chat(short)) - 1
            )
            resumed = submit(server, [follow])
            parity(resumed, expected, require_rejection=False)
            assert resumed["continued"][0]["cached_tokens"] == len(
                tokenizer.chat(short)
            )


def main():
    case, build, mpi = sys.argv[1:]
    build = Path(build).resolve()
    with tempfile.TemporaryDirectory(dir=build) as directory:
        root = Path(directory)
        bundle, attention_bundle, vocab = make_bundle(root, build)
        tokenizer = Tokenizer(root)

        def check_snapshot(policy):
            subprocess.run(
                [
                    mpi,
                    "-n",
                    "2",
                    build / "route_b_spec_state",
                    bundle,
                    "f32",
                    "snapshot-" + policy,
                ],
                check=True,
                timeout=60,
            )

        if case == "overlap_paged_kv":
            check_snapshot("none")
        if case == "prefix_paged_kv":
            subprocess.run(
                [build / "route_b_prefix_cache"], check=True, timeout=15
            )
        for policy in ("sink", "h2o"):
            work = root / policy
            work.mkdir()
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
                "--kv-window",
                "257",
                "--kv-sink",
                "3",
                "--kv-dtype",
                "f16",
                "--kv-evict",
                policy,
            ]
            if case in ("prefix_paged_kv", "overlap_paged_kv"):
                check_snapshot(policy)
            if case == "prefix_paged_kv":
                check_prefix(base, work, vocab)
                attention_work = work / "attention"
                attention_work.mkdir()
                attention_args = list(base)
                attention_args[attention_args.index("--bundle") + 1] = (
                    attention_bundle
                )
                attention_args[attention_args.index("--ranges") + 1] = "0:1,1:2"
                check_prefix(attention_args, attention_work, vocab)
            elif case == "overlap_paged_kv":
                check_overlap(base, tokenizer)
            elif case == "prefix_overlap_paged_kv":
                check_triple(base, tokenizer)
                check_lookup_modes(base, tokenizer)
            else:
                raise ValueError(case)
            print(case, policy, "matched", flush=True)


if __name__ == "__main__":
    main()
