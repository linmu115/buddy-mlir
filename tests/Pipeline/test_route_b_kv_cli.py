"""Run the paged production DSOs via the native CLI, tokenizer, and stage."""

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from route_b_test_support import Resident

BUILD = Path(sys.argv[1]).resolve()
VOCAB = 248080
WIDTH = 8
ZERO = "00" * 32


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle(folder, layers=1):
    words = [""] * VOCAB
    for code in range(33, 127):
        words[code] = chr(code)
    words[256:259] = ["user", "assistant", "\u010a"]
    words[248044:248047] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    words[248068:248070] = ["<think>", "</think>"]
    vocab = folder / "vocab.txt"
    vocab.write_text("\n".join(words) + "\n", encoding="utf-8")
    kernels = []
    roles = [
        (1, "embed"),
        (3, "lm_head"),
        (5, "full_attn_layer"),
        (6, "mtp_layer"),
    ]
    for role, name in roles:
        path = folder / (name + ".so")
        path.symlink_to(BUILD / f"libroute_b_kv_role_{role}.so")
        kernels.append(
            {
                "role": name,
                "path": path.name,
                "abi_version": 2,
                "layout_id": ZERO,
                "shape_id": ZERO,
                "nbytes": path.stat().st_size,
                "sha256": sha(path),
            }
        )
    weights = []
    for owner, elements in [
        ("embed", VOCAB * WIDTH),
        ("head", WIDTH),
        ("full_attn", 24),
        ("mtp", 24),
        ("rope", 2),
    ]:
        path = folder / (owner + ".f32")
        with path.open("wb") as f:
            f.truncate(4 * elements)
            if owner == "embed":
                for idx, word in enumerate(words):
                    if word:
                        f.seek(4 * WIDTH * idx)
                        f.write(
                            struct.pack(
                                "8f",
                                *[
                                    math.sin((1 + idx * (i + 1)) * 0.091)
                                    + 0.7
                                    * math.cos((3 * idx + i * (7 + idx)) * 0.17)
                                    for i in range(WIDTH)
                                ],
                            )
                        )
            if owner == "rope":
                f.write(struct.pack("2f", 0.37, 0.013))
        item = {
            "owner": owner,
            "bucket": "f32",
            "dtype": "f32",
            "elements": elements,
            "nbytes": 4 * elements,
            "path": path.name,
            "sha256": sha(path),
            "layout_id": ZERO,
        }
        if owner == "full_attn":
            item["global_layer_id"] = 0
        weights.append(item)
    if layers == 2:
        first = next(w for w in weights if w["owner"] == "full_attn")
        second = folder / "full_attn-1.f32"
        second.write_bytes((folder / first["path"]).read_bytes())
        weights.append(first | {"global_layer_id": 1, "path": second.name})
    data = {
        "format": "bj47.route-b/1",
        "model_id": "kv-test",
        "shape_id": ZERO,
        "variant": "f32",
        "kernels": "k3",
        "prefill_ime": False,
        "architecture": "Qwen3_5ForCausalLM",
        "activation_type": "f32",
        "pack_version": "qwen3_5-f32/1",
        "total_layers": layers,
        "layer_types": ["full_attn"] * layers,
        "has_mtp": True,
        "context": 512,
        "activation_width": WIDTH,
        "vocab_size": VOCAB,
        "eos_id": 248044,
        "prefill_chunk": 64,
        "kv_heads": 2,
        "head_dim": 4,
        "tokenizer": "qwen3_5",
        "stop_token_ids": [],
        "vocab_file": vocab.name,
        "vocab_sha256": sha(vocab),
        "layouts": dict.fromkeys(
            ["embed", "head", "full_attn", "mtp", "rope"], ZERO
        ),
        "templates": kernels,
        "weights": weights,
    }
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    data["bundle_id"] = hashlib.sha256(canonical).hexdigest()
    path = folder / "route-b.json"
    path.write_text(json.dumps(data))
    return path


def cli(manifest, prompt, flags, count=8):
    rows = len(prompt) + 8
    command = [
        BUILD / "buddy-pp-route-b",
        "--bundle",
        manifest,
        "--prompt",
        prompt,
        "--total-tokens",
        str(rows + count - 1),
        *flags,
    ]
    p = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr
    result = json.loads(p.stdout)
    assert result["prompt_tokens"] == rows, result
    assert len(result["token_ids"]) == count, result
    if "--mtp" in flags:
        assert result["mtp_proposed"] > result["mtp_accepted"], result
    return result["token_ids"]


def check():
    # Keep test-created artifacts in the build tree, including on WSL.
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        manifest = bundle(Path(folder))
        prompt = "abc" * 11
        assert cli(manifest, prompt, []) == cli(
            manifest, prompt, ["--kv-dtype", "f16"]
        )
        # The dense and bounded comparisons see every token at W=640.
        long = "abc" * 181
        expected = cli(manifest, long, ["--kv-context", "640"])
        assert (
            cli(manifest, long, ["--kv-window", "640", "--kv-sink", "3"])
            == expected
        )
        flags = [
            "--kv-dtype",
            "f16",
            "--kv-window",
            "9",
            "--kv-sink",
            "2",
            "--kv-evict",
            "h2o",
        ]
        ref = cli(manifest, long, flags)
        assert (
            cli(
                manifest,
                long,
                [*flags, "--spec-mode", "ngram", "--max-draft", "3"],
            )
            == ref
        )
        assert cli(manifest, long, [*flags, "--mtp", "--max-draft", "3"]) == ref
        # The first verifier frame appends positions 254..257 and then rejects
        # a draft. Replaying through both the backbone and predictor must agree.
        boundary = "a" * 246
        dense = ["--kv-dtype", "f16"]
        assert cli(manifest, boundary, dense) == cli(
            manifest, boundary, [*dense, "--mtp", "--max-draft", "3"]
        )
        short_ref = cli(manifest, prompt, flags)
        with Resident(
            [
                BUILD / "buddy-pp-route-b-serve",
                "--bundle",
                manifest,
                *flags,
                "--serve",
                "--slots",
                "1",
            ],
            None,
        ) as srv:
            srv.until(lambda e: e["event"] == "ready")
            for key, text in [("long", long), ("short", prompt)]:
                srv.submit(key, text, max_new_tokens=8)
                assert srv.done(key)["slot"] == 0
            srv.sequences({"long": ref, "short": short_ref}, ["long", "short"])


def check_eval():
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        directory = Path(folder)
        manifest = bundle(directory, layers=2)
        spec = directory / "eval.json"
        prefix = [97, 98, 99, 98, 97]

        def score(targets, ranks):
            spec.write_text(json.dumps({"prefix": prefix, "targets": targets}))
            args = [
                sys.argv[3],
                "-n",
                str(ranks),
                BUILD / "buddy-pp-route-b",
                "--bundle",
                manifest,
                "--kv-eval",
                spec,
                "--total-tokens",
                str(len(prefix) + len(targets) + 1),
            ]
            if ranks == 2:
                args.extend(["--ranges", "0:1,1:2"])
            p = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=30,
                env=os.environ | {"BUDDY_KV_TIMING": "1"},
            )
            assert p.returncode == 0, p.stderr
            samples = [
                dict(pair.split("=", 1) for pair in line.split()[1:])
                for line in p.stderr.splitlines()
                if line.startswith("pp_kv ")
            ]
            assert {int(s["start"]) for s in samples} == set(range(ranks))
            assert {s["phase"] for s in samples} == {"prefill", "decode"}
            assert all(
                int(s["scan_ns"]) > 0 and int(s["vm_swap_kib"]) >= 0
                for s in samples
            ), samples
            assert all(
                int(s["page_bytes"]) == (2 // ranks) * 16384 for s in samples
            ), samples
            events = [json.loads(line) for line in p.stdout.splitlines()]
            result = next(e for e in events if e.get("kv_eval")) | next(
                e for e in events if "token_ids" in e
            )
            assert result["kv_eval"] and result["prompt_tokens"] == len(prefix)
            assert result["target_tokens"] == len(targets)
            assert result["token_ids"][: len(targets)] == targets
            assert len(result["token_ids"][len(targets) :]) == 2
            assert result["greedy_tokens"] == 2
            assert result["greedy_decode_seconds"] > 0
            assert (
                math.isfinite(result["target_nll"]) and result["target_nll"] > 0
            )
            assert math.isclose(
                result["perplexity"],
                math.exp(result["target_nll"] / len(targets)),
                rel_tol=1.0e-6,
            )
            return result

        # These logits differ by precisely one on the same prefix.
        low = score([200], 1)
        high = score([201], 1)
        assert math.isclose(
            low["target_nll"] - high["target_nll"], 1, abs_tol=1.0e-5
        )
        a = score([99, 200, 101], 1)
        b = score([99, 200, 101], 2)
        assert (
            a["target_nll"] == b["target_nll"]
            and a["token_ids"] == b["token_ids"]
        )


if __name__ == "__main__":
    if sys.argv[2:3] == ["eval"]:
        check_eval()
    else:
        check()
