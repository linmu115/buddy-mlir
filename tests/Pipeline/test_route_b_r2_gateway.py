"""Start two independent HTTP/MPI engines against one Q8_0 checkpoint directory."""

import json
import select
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from test_route_b_unified_kv import chat, make_bundle

GATEWAY = Path(__file__).resolve().parents[2] / "tools/route_b_serve/server.py"


def request(command, body, cache_dir):
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
        try:
            assert select.select([proc.stdout], [], [], 60)[0], (
                "gateway startup"
            )
            ready = json.loads(proc.stdout.readline())
            assert ready["event"] == "http_ready" and len(ready["pids"]) == 2
            # Verify launcher forwarding all the way to each MPI rank.
            for pid in ready["pids"]:
                argv = (
                    Path(f"/proc/{pid}/cmdline")
                    .read_bytes()
                    .decode()
                    .split("\0")
                )
                for flag in ("--pin-cores", "--use-tcm", "--thp"):
                    assert flag in argv, argv
                for flag, value in (
                    ("--spin-us", "25"),
                    ("--kv-dtype", "q8_0"),
                    ("--prefix-cache-dir", str(cache_dir)),
                    ("--prefix-cache-disk-mb", "8"),
                ):
                    assert argv[argv.index(flag) + 1] == value, argv
            url = f"http://127.0.0.1:{ready['port']}/v1/chat/completions"
            data = json.dumps(
                body | {"route_b_metrics": True, "max_tokens": 4}
            ).encode()
            req = Request(url, data, {"Content-Type": "application/json"})
            with urlopen(req, timeout=60) as response:
                return json.load(response)["route_b"]
        finally:
            proc.terminate()
            assert proc.wait(timeout=30) == 0


def main():
    build, mpi = Path(sys.argv[1]).resolve(), sys.argv[2]
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        root = Path(tmp)
        index, _, _ = make_bundle(root, build)
        cache_dir = root / "prefix"
        command = [
            sys.executable,
            GATEWAY,
            "--binary",
            build / "buddy-pp-route-b-serve",
            "--mpiexec",
            mpi,
            "--ranks",
            "2",
            "--ranges",
            "0:2,2:4",
            "--bundle",
            index,
            "--port",
            "0",
            "--slots",
            "2",
            "--mtp-overlap",
            "--max-draft",
            "2",
            "--pin-cores",
            "--spin-us",
            "25",
            "--use-tcm",
            "--thp",
            "--kv-dtype",
            "q8_0",
            "--prefix-cache-dir",
            cache_dir,
            "--prefix-cache-disk-mb",
            "8",
        ]
        body = chat("abcde" * 14, "continue")
        cold = request(command, body, cache_dir)
        assert cold["cached_tokens"] == 0 and len(cold["token_ids"]) == 4
        warm = request(command, body, cache_dir)
        assert (
            warm["cached_tokens"] > 0 and warm["token_ids"] == cold["token_ids"]
        )
        print("HTTP Q8_0 MTP restart restored", warm["cached_tokens"], "tokens")


if __name__ == "__main__":
    main()
