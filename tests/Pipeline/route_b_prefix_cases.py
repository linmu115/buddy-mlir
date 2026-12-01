"""Two-rank resident tests for exact prefix reuse on nonzero decoder state."""

import hashlib
import json
import os
import random
import shutil
import struct
import sys
import tempfile
from pathlib import Path

from route_b_test_support import Resident

TOOL = Path(__file__).resolve().parents[2] / "tools/route_b_serve"
sys.path.insert(0, str(TOOL))
from qwen_bpe import Tokenizer, byte_alphabet  # noqa: E402

START, END = "<|im_start|>", "<|im_end|>"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chat_assets(root, hybrid):
    start_id = 248045 if hybrid else 260
    special = {START: start_id, END: start_id + 1}
    chars = {ch: b for b, ch in byte_alphabet().items()}
    words = [""] * (start_id + 2)
    for word, token in (chars | special).items():
        words[token] = word
    (root / "chat-vocab.txt").write_text(
        "\n".join(words) + "\n", encoding="utf8"
    )
    tokenizer = {
        "model": {
            "type": "BPE",
            "ignore_merges": False,
            "byte_fallback": False,
            "dropout": None,
            "vocab": chars | special,
            "merges": [],
        },
        "normalizer": {"type": "NFC"},
        "added_tokens": [{"id": i, "content": s} for s, i in special.items()],
        "pre_tokenizer": {
            "pretokenizers": [
                {
                    "behavior": "Isolated",
                    "invert": False,
                    "pattern": {"Regex": "(?s).+"},
                },
                {"use_regex": False, "add_prefix_space": False},
            ]
        },
    }
    files = {
        "tokenizer.json": json.dumps(tokenizer),
        "tokenizer_config.json": "{}",
        "unicode.json": json.dumps(
            {
                "decompose": {},
                "compose": {},
                "order": {},
                "classes": {"space": [[32, 32]]},
            }
        ),
        "chat_template.jinja": (
            "{% for m in messages %}<|im_start|>{{ m.role }}\n"
            "{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        ),
    }
    for name, data in files.items():
        (root / name).write_text(data)
    shutil.copyfile(TOOL / "qwen_bpe.py", root / "qwen_bpe.py")
    return {name: digest(root / name) for name in [*files, "qwen_bpe.py"]}


def make_hybrid(root, index, build):
    # Same 3:1 block and 48:16 layer counts as the 27B model. Each rank
    # exercises both state types and both heads of each strided KV slice.
    layers = ["gdn", "gdn", "gdn", "full_attn"] * 16
    index.update(
        architecture="Qwen3_5ForCausalLM",
        variant="f32",
        tokenizer="qwen3_5",
        total_layers=len(layers),
        layer_types=layers,
        pack_version="qwen3_5-f32/1",
        prefill_ime=False,
        activation_width=8,
        context=256,
        kv_heads=2,
        head_dim=8,
        vocab_size=248070,
        eos_id=248044,
        weights=[],
        templates=[],
    )
    zero = index["shape_id"]
    index["layouts"] = dict.fromkeys(["embed", "head", "rope", *layers], zero)
    for role, name in [
        (1, "embed"),
        (3, "lm_head"),
        (4, "gdn_layer"),
        (5, "full_attn_layer"),
    ]:
        path = root / (name + ".so")
        shutil.copy(build / f"libroute_b_prefix_hybrid_{role}.so", path)
        index["templates"].append(
            {
                "role": name,
                "path": path.name,
                "abi_version": 2,
                "layout_id": zero,
                "shape_id": zero,
                "nbytes": path.stat().st_size,
                "sha256": digest(path),
            }
        )
    rng = random.Random(42017)

    def floats(n, scale):
        return struct.pack(
            f"<{n}f", *(rng.uniform(-scale, scale) for _ in range(n))
        )

    def weight(owner, data, layer=None):
        path = root / f"prefix-{owner}-{layer}.f32"
        path.write_bytes(data)
        entry = {
            "owner": owner,
            "bucket": "f32",
            "path": path.name,
            "elements": len(data) // 4,
            "dtype": "f32",
            "nbytes": len(data),
            "layout_id": zero,
            "sha256": digest(path),
        }
        if layer is not None:
            entry["global_layer_id"] = layer
        index["weights"].append(entry)

    table = floats(257 * 8, 1)
    nbytes = 248070 * 8 * 4
    weight("embed", (table * (nbytes // len(table) + 1))[:nbytes])
    weight("head", floats(512, 1))
    weight("rope", struct.pack("<4f", 1.0, 0.1, 0.01, 0.001))
    for layer, owner in enumerate(layers):
        weight(owner, floats(512, 0.3), layer)


def lcp(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def check_prefix(root, manifest, index, build, mpi, save, hybrid, native=False):
    if hybrid:
        make_hybrid(root, index, build)
    runtime = root / "libbj47_kernel_runtime.so"
    shutil.copy(build / "libroute_b_mock_1.so", runtime)
    assets = chat_assets(root, hybrid)
    index.update(
        vocab_file="chat-vocab.txt",
        runtime_sha256=digest(runtime),
        vocab_sha256=digest(root / "chat-vocab.txt"),
        tokenizer_assets=assets,
    )
    save(manifest, index)
    if native:
        verify_native(root, manifest, build, mpi, compare_canonical=False)
        return
    tokenizer = Tokenizer(root)
    n = index["total_layers"]
    ranges = f"0:{n // 2},{n // 2}:{n}"
    common = [
        mpi,
        "-n",
        "2",
        build / "buddy-pp-route-b-serve",
        "--bundle",
        manifest,
        "--ranges",
        ranges,
        "--serve",
        "--slots",
        "1",
    ]
    base_env = dict(os.environ, CHECK_ROUTE_B_PREFIX="1")
    vocab = index["vocab_size"]
    cache = [
        "--prefix-cache",
        "--prefix-cache-max-mb",
        "16",
        "--prefix-cache-max-entries",
        "16",
    ]
    new_tokens = 4

    def env(name):
        return base_env | {"BUDDY_PP_DUMP_LOGITS": str(root / name)}

    def request(server, name, messages):
        chat = {"messages": messages}
        server.send(
            cmd="submit", req_id=name, chat=chat, max_new_tokens=new_tokens
        )
        accepted = server.until(lambda e: e["event"] in ("accepted", "error"))
        assert accepted["event"] == "accepted", accepted
        assert accepted["req_id"] == name, accepted
        ids = tokenizer.chat(chat)
        assert accepted["prompt_tokens"] == len(ids), (accepted, ids)
        server.done(name)
        tokens = [
            e["token_id"]
            for e in server.log
            if e.get("req_id") == name and e["event"] == "token"
        ]
        assert len(tokens) == new_tokens, tokens
        return accepted, tokens, ids

    def cold(name, messages, wire="f32"):
        # Each comparison starts in a fresh process with an empty cache.
        path = "cold-" + name
        with Resident([*common, *cache, "--wire", wire], env(path)) as server:
            server.until(lambda e: e["event"] == "ready")
            accepted, tokens, _ = request(server, name, messages)
            assert accepted["cached_tokens"] == 0, accepted
        logits = (root / (path + ".slot0")).read_bytes()
        assert len(logits) == len(tokens) * 4 * vocab
        return tokens, logits

    def msg(role, content):
        return {"role": role, "content": content}

    system = msg("system", "reply in lowercase")
    seed = [system, msg("user", "a warm test")]
    expected = []
    # Interleave an unrelated history. The allocator reuses and overwrites
    # the same serving slot, so a surviving ID has to restore owned bytes.
    with Resident([*common, *cache], env("warm")) as server:
        ready = server.until(lambda e: e["event"] == "ready")
        assert len(ready["pids"]) == 2 and ready["slots"] == 1, ready

        def compare(name, history):
            event, tokens, ids = request(server, name, history)
            reference, logits = cold(name, history)
            assert tokens == reference, (name, tokens, reference)
            expected.append(logits)
            return event["cached_tokens"], tokens, ids

        matched, first, seed_ids = compare("seed", seed)
        assert matched == 0
        _, _, unrelated = compare("unrelated", [msg("user", "new subject")])
        system_end = seed_ids.index(tokenizer.added[START], 1)
        fork = [system, msg("user", "a warm turn")]
        matched, fork_output, fork_ids = compare("fork", fork)
        want = system_end if hybrid else lcp(seed_ids, fork_ids)
        assert matched == want, ("fork", matched, want)
        assert lcp(unrelated, seed_ids) < system_end
        # Production head fixture selects a printable single-byte token. The
        # complete emitted sequence is present verbatim in the next request.
        assistant = "".join(map(chr, first))
        later = seed + [msg("assistant", assistant), msg("user", "continue")]
        matched, later_output, later_ids = compare("assistant-boundary", later)
        assert later_ids[: len(seed_ids) + len(first)] == seed_ids + first
        assert matched == len(seed_ids) + len(first), (
            "assistant-boundary",
            matched,
        )
        # Change the first assistant token to select the earlier prefill snapshot.
        replacement = "z" if assistant[0] != "z" else "y"
        altered = seed + [msg("assistant", replacement), msg("user", "more")]
        matched, _, altered_ids = compare("prefill-boundary", altered)
        assert lcp(altered_ids, later_ids) == len(seed_ids)
        assert matched == len(seed_ids), ("prefill-boundary", matched)
        matched, _, _ = compare("exact", seed)
        if hybrid:
            assert 0 <= matched < len(seed_ids), ("exact", matched)
        else:
            assert matched == len(seed_ids) - 1, ("exact", matched)
        assert (
            len({tuple(first), tuple(fork_output), tuple(later_output)}) > 1
            or len(set(expected)) > 1
        )

    raw = (root / "warm.slot0").read_bytes()
    row_bytes = new_tokens * vocab * 4
    assert len(raw) == len(expected) * row_bytes
    for i, ref in enumerate(expected):
        got = raw[i * row_bytes : (i + 1) * row_bytes]
        assert got == ref, ("raw fp32 logits differ", i, lcp(got, ref) // 4)
    # Two queued admissions share a prefix while both slots are active.
    # Each raw slot dump is compared with an independent two-rank f16 run.
    cross_messages = seed + [msg("assistant", "z"), msg("user", "second slot")]
    slot_inputs = [("first-slot", seed), ("second-slot", cross_messages)]
    with Resident(
        [*common[:-1], "2", *cache, "--wire", "f16"], env("cross")
    ) as server:
        server.until(lambda e: e["event"] == "ready")
        lines = [
            {
                "cmd": "submit",
                "req_id": name,
                "chat": {"messages": messages},
                "max_new_tokens": new_tokens,
            }
            for name, messages in slot_inputs
        ]
        server.proc.stdin.write(
            "".join(json.dumps(line) + "\n" for line in lines)
        )
        server.proc.stdin.flush()
        server.until(
            lambda _: sum(e["event"] == "done" for e in server.log) == 2
        )
        admissions = {
            e["req_id"]: e for e in server.log if e["event"] == "accepted"
        }
        left, right = [admissions[name] for name, _ in slot_inputs]
        assert left["slot"] != right["slot"] and left["cached_tokens"] == 0, (
            admissions
        )
        assert right["cached_tokens"] == len(seed_ids), admissions
        log = server.log
    for name, messages in slot_inputs:
        ref_tokens, ref_logits = cold(name, messages, wire="f16")
        got = [
            e["token_id"]
            for e in log
            if e["event"] == "token" and e["req_id"] == name
        ]
        assert got == ref_tokens, (name, got, ref_tokens)
        slot = admissions[name]["slot"]
        assert (root / f"cross.slot{slot}").read_bytes() == ref_logits, name

    # With one entry, the unrelated completed turn must evict every seed checkpoint.
    tiny = [*cache[:-1], "1"]
    with Resident([*common, *tiny], env("lru")) as server:
        server.until(lambda e: e["event"] == "ready")
        request(server, "old", seed)
        request(server, "replace", [msg("user", "new subject")])
        admission, _, _ = request(server, "evicted", later)
        assert admission["cached_tokens"] == (
            0 if hybrid else lcp(unrelated, later_ids)
        ), admission
    print(
        f"Compared {len(expected)} requests, {len(expected) * new_tokens} full logit rows on two ranks."
    )


def verify_native(work, manifest, build, mpi, compare_canonical):
    """Compare every warmed float with the original cache-off P64 kernel."""
    model = json.loads(manifest.read_bytes())
    layers = model["total_layers"]
    chunk = model["prefill_chunk"]
    tokenizer = Tokenizer(manifest.parent)
    common = [
        mpi,
        "-n",
        "2",
        build / "buddy-pp-route-b-serve",
        "--bundle",
        manifest,
        "--ranges",
        f"0:{layers // 2},{layers // 2}:{layers}",
        "--serve",
        "--slots",
        "1",
    ]
    cache = [
        "--prefix-cache",
        "--prefix-cache-max-mb",
        "64",
        "--prefix-cache-max-entries",
        "16",
    ]
    turns = []

    def chat(system, user):
        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "enable_thinking": False,
        }

    # Two independent histories share exactly 128 or 145 real encoded tokens.
    # Qwen isolates consecutive digits, so this works with the release BPE too.
    for shared, digit in ((128, "1"), (145, "2")):
        for count in range(shared + 1):
            first = chat(digit * count, "zero")
            second = chat(digit * count, "one")
            first_ids = tokenizer.chat(first)
            second_ids = tokenizer.chat(second)
            match = lcp(first_ids, second_ids)
            if match == shared:
                break
        else:
            raise AssertionError(
                f"could not encode a pair sharing {shared} tokens"
            )
        turns.extend([(first, 0), (second, shared // chunk * chunk)])

    def invoke(label, flags, requests, wire):
        path = work / label
        env = os.environ | {"BUDDY_PP_DUMP_LOGITS": str(path)}
        output = []
        with Resident(
            [*common, *flags, "--wire", wire], env, event_timeout=90
        ) as server:
            assert (
                len(server.until(lambda e: e["event"] == "ready")["pids"]) == 2
            )
            for i, (prompt, wanted) in enumerate(requests):
                req = str(i)
                server.send(
                    cmd="submit", req_id=req, chat=prompt, max_new_tokens=3
                )
                accepted = server.until(
                    lambda e: e["event"] in ("accepted", "error")
                )
                assert accepted["event"] == "accepted", accepted
                assert accepted.get("cached_tokens", 0) == wanted, (
                    label,
                    i,
                    accepted,
                    wanted,
                )
                server.done(req)
                output.append(
                    [
                        e["token_id"]
                        for e in server.log
                        if e["event"] == "token" and e["req_id"] == req
                    ]
                )
        data = (work / (label + ".slot0")).read_bytes()
        assert len(data) == sum(map(len, output)) * model["vocab_size"] * 4
        assert all(len(ids) == 3 for ids in output)
        return output, data

    for wire in ("f32", "f16"):
        baseline = invoke(
            "native-release-" + wire, [], [(c, 0) for c, _ in turns], wire
        )
        warm = invoke(
            "native-warm-" + wire,
            [*cache, "--prefix-cache-native-prefill"],
            turns,
            wire,
        )
        assert warm[0] == baseline[0], (wire, warm[0], baseline[0])
        assert warm[1] == baseline[1], (
            wire,
            "native P64 logits",
            lcp(warm[1], baseline[1]) // 4,
        )
    if not compare_canonical:
        # The fixture maps each digit to one token, so both prompts end at
        # precisely the target position even with the chat delimiters.
        one_entry = [*cache[:-1], "1"]
        scaffold = len(tokenizer.chat(chat("x", "z")))

        def at_length(count):
            prompt = chat("x" + "3" * (count - scaffold), "z")
            assert len(tokenizer.chat(prompt)) == count
            return prompt

        # The sole entry ends at exactly the prompt length. Replaying the
        # previous chunk needs an earlier checkpoint, which was evicted.
        aligned = at_length(2 * chunk)
        repeated = [(aligned, 0), (aligned, 0)]
        ref = invoke("aligned-cold", [], repeated, "f32")
        exact = invoke(
            "aligned-one-entry",
            [*one_entry, "--prefix-cache-native-prefill"],
            repeated,
            "f32",
        )
        assert exact == ref, "aligned exact fallback differs from uncached P64"

        # After three samples from context-2 input tokens, the KV cursor is
        # exactly context. The last emitted ID has no corresponding KV row.
        # Checkpointing the completed turn must neither write that row nor
        # prevent a subsequent request from reusing the same serving slot.
        full = at_length(model["context"] - 2)
        ids, logits = invoke(
            "full-cursor", one_entry, [(full, 0), (full, 0)], "f32"
        )
        rows_bytes = len(ids[0]) * model["vocab_size"] * 4
        assert ids[0] == ids[1] and logits[:rows_bytes] == logits[rows_bytes:]
    if compare_canonical:
        # Check the real W4 GDN and attention binaries at a second boundary
        # that lies inside a native block, using a fresh canonical cold process.
        first, second = turns[2][0], turns[3][0]
        tokens = tokenizer.chat(first)
        system = tokens.index(tokenizer.added[START], 1)
        actual_ids, actual_logits = invoke(
            "w4-canonical", cache, [(first, 0), (second, system)], "f32"
        )
        ref_ids, ref_logits = invoke(
            "w4-canonical-cold", cache, [(second, 0)], "f32"
        )
        assert actual_ids[1:] == ref_ids
        assert actual_logits[-len(ref_logits) :] == ref_logits, (
            "warm W4 fp32 logits"
        )
    print(
        f"{model['variant']} native P64: two ranks, f32/f16 wire, aligned and ragged fork, identical IDs and logits"
    )


if __name__ == "__main__":
    manifest, build, mpi = sys.argv[1:]
    with tempfile.TemporaryDirectory() as folder:
        verify_native(
            Path(folder),
            Path(manifest),
            Path(build),
            mpi,
            compare_canonical=True,
        )
