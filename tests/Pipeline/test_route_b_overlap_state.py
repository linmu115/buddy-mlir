"""Exercise TemplateStage with two live verifications on each pipeline rank."""

import hashlib
import json
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def fixture(root, build):
    zero = "00" * 32
    types = ["gdn", "full_attn"] * 2
    vocab, width = 248070, 8
    index = {
        "format": "bj47.route-b/1",
        "model_id": "overlap-state-fixture",
        "architecture": "Qwen3_5ForCausalLM",
        "shape_id": zero,
        "variant": "f32",
        "kernels": "k3",
        "prefill_ime": False,
        "pack_version": "qwen3_5-f32/1",
        "activation_type": "f32",
        "has_mtp": True,
        "total_layers": len(types),
        "layer_types": types,
        "context": 256,
        "prefill_chunk": 64,
        "activation_width": width,
        "kv_heads": 2,
        "head_dim": 8,
        "vocab_size": vocab,
        "eos_id": 248044,
        "tokenizer": "qwen3_5",
        "stop_token_ids": [],
        "vocab_file": "vocab.txt",
        "templates": [],
        "layouts": dict.fromkeys(
            ["embed", "head", "rope", "mtp", *types], zero
        ),
        "weights": [],
    }
    words = [""] * vocab
    names = {
        97: "a",
        98: "b",
        198: "Ċ",
        199: "user",
        200: "assistant",
        248044: "<|endoftext|>",
        248045: "<|im_start|>",
        248046: "<|im_end|>",
        248068: "<think>",
        248069: "</think>",
    }
    for token, word in names.items():
        words[token] = word
    (root / index["vocab_file"]).write_text("\n".join(words) + "\n")

    roles = {
        "embed": 1,
        "lm_head": 3,
        "gdn_layer": 4,
        "full_attn_layer": 5,
        "mtp_layer": 6,
    }
    for role, number in roles.items():
        kernel = root / f"{role}.so"
        kernel.symlink_to(build / f"libroute_b_prefix_hybrid_{number}.so")
        index["templates"].append(
            {
                "role": role,
                "path": kernel.name,
                "abi_version": 2,
                "layout_id": zero,
                "shape_id": zero,
                "nbytes": kernel.stat().st_size,
                "sha256": hashlib.sha256(kernel.read_bytes()).hexdigest(),
            }
        )

    def weight(owner, data, layer=None):
        path = root / f"{owner}-{layer}.f32"
        path.write_bytes(data)
        entry = {
            "owner": owner,
            "bucket": "f32",
            "dtype": "f32",
            "path": path.name,
            "nbytes": len(data),
            "layout_id": zero,
            "elements": len(data) // 4,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        if layer is not None:
            entry["global_layer_id"] = layer
        index["weights"].append(entry)

    rng = random.Random(474)

    def floats(count):
        return struct.pack(
            f"<{count}f", *(rng.uniform(-0.3, 0.3) for _ in range(count))
        )

    period = floats(257 * width)
    nbytes = vocab * width * 4
    weight("embed", (period * (1 + nbytes // len(period)))[:nbytes])
    for owner in ("head", "mtp"):
        weight(owner, floats(512))
    weight("rope", struct.pack("<4f", 1.0, 0.1, 0.01, 0.001))
    for i, owner in enumerate(types):
        weight(owner, floats(512), i)
    canonical = json.dumps(
        index, sort_keys=True, separators=(",", ":")
    ).encode()
    index["bundle_id"] = hashlib.sha256(canonical).hexdigest()
    path = root / "route-b.json"
    path.write_text(json.dumps(index))
    return path


def check_cli(build, mpi, bundle, wire):
    base = [
        mpi,
        "-n",
        "2",
        build / "buddy-pp-route-b",
        "--bundle",
        bundle,
        "--ranges",
        "0:2,2:4",
        "--spec-mode",
        "mtp",
        "--max-draft",
        "2",
        "--total-tokens",
        "30",
        "--wire",
        wire,
    ]

    def infer(*args):
        return json.loads(subprocess.check_output([*base, *args], timeout=45))

    prompts = ("ab", "babbbaba")
    references = [infer("--prompt", prompt) for prompt in prompts]
    result = infer(
        "--mtp-overlap", "--prompt", prompts[0], "--prompt", prompts[1]
    )
    assert len(references[0]["token_ids"]) > len(references[1]["token_ids"]) > 2
    for slot, (actual, expected) in enumerate(
        zip(result["streams"], references, strict=True)
    ):
        assert actual == expected, (wire, slot, actual, expected)
        print(
            f"{wire} slot={slot} tokens={len(actual['token_ids'])} token_diff=0"
        )


if __name__ == "__main__":
    build, mpi = sys.argv[1:]
    build = Path(build).resolve()
    with tempfile.TemporaryDirectory(dir=build) as directory:
        bundle = fixture(Path(directory), build)
        for wire in ("f16", "f32"):
            subprocess.run(
                [
                    mpi,
                    "-n",
                    "2",
                    build / "route_b_spec_state",
                    bundle,
                    wire,
                    "pending-only",
                ],
                check=True,
                timeout=45,
            )
            check_cli(build, mpi, bundle, wire)
