#!/usr/bin/env python3
"""Audit a unified cross-build and package the deployment overlay."""

import argparse
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(args):
    old = json.loads(args.base_manifest.read_bytes())
    new = json.loads((args.overlay / "route-b.json").read_bytes())
    mutable = {"templates", "bundle_id", "runtime_sha256"}
    if {k: v for k, v in old.items() if k not in mutable} != {
        k: v for k, v in new.items() if k not in mutable
    }:
        raise ValueError("base manifest assets or model configuration differ")
    canonical = json.dumps(
        {k: v for k, v in new.items() if k != "bundle_id"},
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=False,
    ).encode()
    if hashlib.sha256(canonical).hexdigest() != new["bundle_id"]:
        raise ValueError("incorrect unified bundle ID")
    if (
        len(old["weights"]) != 134
        or sha(args.overlay / new["runtime"]) != new["runtime_sha256"]
    ):
        raise ValueError("expected production weights and a verified runtime")

    def check_riscv(path):
        # ELF64, little-endian, EM_RISCV. Also validate executable vs DSO
        # linkage via the packaged runner/manifest receipts and dynamic symbols.
        with path.open("rb") as stream:
            header = stream.read(20)
        if (
            header[:6] != b"\x7fELF\x02\x01"
            or int.from_bytes(header[18:20], "little") != 243
        ):
            raise ValueError(
                f"expected a little-endian ELF64 RISC-V binary: {path.name}"
            )

    check_riscv(args.runner)
    check_riscv(args.overlay / new["runtime"])
    roles = {t["role"]: t for t in old["templates"]}
    if set(roles) != {
        "embed",
        "lm_head",
        "gdn_layer",
        "full_attn_layer",
        "mtp_layer",
    }:
        raise ValueError("expected all five production roles")
    if len(new["templates"]) != len(roles) or set(roles) != {
        t["role"] for t in new["templates"]
    }:
        raise ValueError("unified template roles differ")
    leases = {"bj47_gdn_tcm_acquire", "bj47_gdn_tcm_release"}
    if args.v2:
        runtime = subprocess.check_output(
            [
                args.nm,
                "-D",
                "--defined-only",
                "--format=posix",
                args.overlay / new["runtime"],
            ],
            text=True,
        )
        if (leases | {"bj47_pool_options"}) - {
            line.split()[0] for line in runtime.splitlines()
        }:
            raise ValueError("component runtime lacks TCM or worker controls")
    templates = {}
    for item in new["templates"]:
        role = item["role"]
        path = args.overlay / item["path"]
        check_riscv(path)
        for key in (
            "layout_id",
            "shape_id",
            "f32_elements",
            "i8_elements",
            "abi_version",
        ):
            if item[key] != roles[role][key]:
                raise ValueError(f"{path.name}: mismatched {key}")
        if path.stat().st_size != item["nbytes"] or sha(path) != item["sha256"]:
            raise ValueError(f"{path.name}: incorrect ELF receipt")
        dyn = subprocess.check_output(
            [args.nm, "-D", "--defined-only", "--format=posix", path], text=True
        )
        names = {line.split()[0] for line in dyn.splitlines()}
        if set(item["symbols"]) - names:
            raise ValueError(f"{path.name}: missing declared ABI symbols")
        templates[role] = {"sha256": sha(path), "nbytes": path.stat().st_size}
        attention = role in {"full_attn_layer", "mtp_layer"}
        ops = []
        required = set()
        if attention:
            required.add(
                "layer_kv_rows_v1"
                if role == "full_attn_layer"
                else "mtp_kv_rows_v1"
            )
            ops += ["vfwcvt.f.f.v", "vfncvt.f.f.w"]
        if args.v2:
            if attention:
                required.add("bj47_kv_q8_0_v1")
                ops += ["vsext.vf4", "vfredosum.vs"]
            if role in {"gdn_layer", "full_attn_layer", "mtp_layer"}:
                ops.append("smt.vmadot.hp")
            if role in {"lm_head", "gdn_layer", "full_attn_layer"}:
                required.add(
                    "lm_head_decode_slots_v1"
                    if role == "lm_head"
                    else "layer_decode_slots_v1"
                )
                local = subprocess.check_output(
                    [args.nm, "--defined-only", path], text=True
                )
                for m in (2, 4):
                    if not re.search(
                        r"_mlir_ciface_k3_q4_plain_m" + str(m) + r"_k", local
                    ):
                        raise ValueError(
                            f"{role}: missing M={m} packed projection"
                        )
                if (
                    role == "lm_head"
                    and "_m2_k5120_n248320_decode_slots" not in local
                ):
                    raise ValueError(
                        "production head lacks shared two-slot projection"
                    )
            if role == "gdn_layer":
                imports = subprocess.check_output(
                    [args.nm, "-D", "-u", path], text=True
                )
                if leases - {line.split()[-1] for line in imports.splitlines()}:
                    raise ValueError("GDN lacks TCM lease hooks")
            templates[role]["verified_capabilities"] = sorted(required)
        if required - names:
            raise ValueError(f"{role}: missing {sorted(required - names)}")
        if ops:
            asm = subprocess.check_output(
                [args.objdump, "-d", "--mattr=+v,+zfh,+zvfh,+xsmtvdotii", path],
                text=True,
            )
            for op in ops:
                matches = [
                    line.strip()
                    for line in asm.splitlines()
                    if re.search(r"\b" + re.escape(op) + r"\b", line)
                ]
                if not matches:
                    raise ValueError(f"{path.name}: missing {op}")
                templates[role][op] = {
                    "count": len(matches),
                    "first": matches[0],
                }
    return {
        "bundle_id": new["bundle_id"],
        "base_manifest_sha256": sha(args.base_manifest),
        "runner_sha256": sha(args.runner),
        "runtime_sha256": new["runtime_sha256"],
        "matching_weight_entries": len(new["weights"]),
        "weight_records_sha256": hashlib.sha256(
            json.dumps(
                new["weights"], sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest(),
        "matching_weight_bytes": sum(w["nbytes"] for w in new["weights"]),
        "templates": templates,
    }


def package(args):
    receipts = audit(args)
    src = Path(__file__).resolve().parent
    repo = src.parents[3]
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as work:
        work = Path(work)
        kit = work / (
            "track-ultimate-v2-board-kit"
            if args.v2
            else "track-kv-ultimate-board-kit"
        )
        kit.mkdir()
        shutil.copy2(
            src / ("README-v2.md" if args.v2 else "README.md"),
            kit / "README.md",
        )
        driver = "bench_v2.py" if args.v2 else "run-benchmarks"
        for name in ("prepare.py", "rank-ultimate", driver):
            shutil.copy2(src / name, kit / name)
        shutil.copy2(
            src.parent / "bench_mtp_overlap.py", kit / "bench_mtp_overlap.py"
        )
        shutil.copy2(repo / "tools/route_b_serve/server.py", kit / "server.py")
        if not args.v2:
            shutil.copy2(src.parent / "bench_kv.py", kit / "bench_kv.py")
            shutil.copy2(args.corpus, kit / "natural-corpus.txt")
        shutil.copytree(args.overlay, kit / "overlay")
        shutil.copy2(args.runner, kit / "overlay/buddy-pp-route-b")
        (kit / "build-receipts.json").write_text(
            json.dumps(receipts, indent=2) + "\n"
        )
        files = sorted(p for p in kit.rglob("*") if p.is_file())
        (kit / "SHA256SUMS").write_text(
            "".join(f"{sha(p)}  {p.relative_to(kit)}\n" for p in files)
        )
        archive = work / (kit.name + ".tar.gz")
        with (
            archive.open("wb") as raw,
            gzip.GzipFile(
                fileobj=raw, mode="wb", filename="", mtime=0
            ) as compressed,
            tarfile.open(fileobj=compressed, mode="w") as tar,
        ):
            for p in (kit, *sorted(kit.rglob("*"))):
                info = tar.gettarinfo(str(p), str(p.relative_to(work)))
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                if p.is_file():
                    with p.open("rb") as stream:
                        tar.addfile(info, stream)
                else:
                    tar.addfile(info)
        archive = archive.replace(args.output / archive.name)
        checksum = f"{sha(archive)}  {archive.name}\n"
        archive.with_suffix(archive.suffix + ".sha256").write_text(checksum)
    print(json.dumps(receipts, indent=2))
    print(checksum, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("overlay", "runner", "base-manifest", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--objdump", default="llvm-objdump")
    parser.add_argument("--nm", default="riscv64-linux-gnu-nm")
    parser.add_argument(
        "--v2",
        action="store_true",
        help="Audit and package the R1 + R2 production overlay",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help="Corpus for the original long-context benchmark",
    )
    args = parser.parse_args()
    if not args.v2 and not args.corpus:
        parser.error("--corpus is required for the original benchmark")
    package(args)
