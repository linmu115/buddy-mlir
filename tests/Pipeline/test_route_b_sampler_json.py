"""Exercise both PP selectors through the gateway and reuse the same slots."""

import json
import select
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from route_b_test_support import Resident
from test_route_b_overlap_state import fixture
from test_route_b_r2_gateway import GATEWAY


def exercise(build, mpi, bundle, flags, reference):
    command = [
        sys.executable,
        GATEWAY,
        "--binary",
        build / "buddy-pp-route-b",
        "--mpiexec",
        mpi,
        "--ranks",
        "2",
        "--ranges",
        "0:2,2:4",
        "--bundle",
        bundle,
        "--port",
        "0",
        "--slots",
        "2",
        *flags,
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
        try:
            assert select.select([proc.stdout], [], [], 60)[0]
            port = json.loads(proc.stdout.readline())["port"]

            def chat(**options):
                body = {
                    "messages": [{"role": "user", "content": "ab"}],
                    "max_tokens": 8,
                    "route_b_metrics": True,
                    **options,
                }
                req = Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json.dumps(body).encode(),
                    {"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=60) as resp:
                    return json.load(resp)

            def ids(**options):
                return chat(**options)["route_b"]["token_ids"]

            baseline = ids()
            assert baseline == ids(temperature=0) == reference
            options = {"temperature": 0.8, "top_p": 0.9, "min_p": 0.05}
            first = ids(**options, seed=42)
            assert first == ids(**options, seed=42) != ids(**options, seed=43)
            formats = [
                {"type": "json_object"},
                {
                    "type": "json_schema",
                    "json_schema": {"schema": {"properties": {"ok": {}}}},
                },
            ]
            for fmt in formats:
                reply = chat(response_format=fmt)
                choice = reply["choices"][0]
                value = json.loads(choice["message"]["content"])
                assert choice["finish_reason"] == "stop" and isinstance(
                    value, dict
                )
                if fmt["type"] == "json_schema":
                    assert value == {"ok": 1}, value
            for invalid in (
                {"temperature": True},
                {"top_k": -1},
                {"top_p": 0},
                {"min_p": 2},
                {"seed": 2**64},
                {"response_format": []},
            ):
                try:
                    chat(**invalid)
                except HTTPError as error:
                    assert error.code == 400
                else:
                    raise AssertionError(invalid)
            assert ids() == baseline
        finally:
            proc.terminate()
            assert proc.wait(timeout=30) == 0


def main():
    build, mpi = Path(sys.argv[1]), sys.argv[2]
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        root = Path(tmp)
        bundle = fixture(root, build)
        vocab = root / "vocab.txt"
        words = vocab.read_text().splitlines()
        words[99:102] = ['{"ok":', '{"other":', "1}"]
        vocab.write_text("\n".join(words) + "\n")
        cmd = [
            mpi,
            "-n",
            "2",
            build / "buddy-pp-route-b",
            "--bundle",
            bundle,
            "--ranges",
            "0:2,2:4",
            "--prompt",
            "ab",
            "--total-tokens",
            "30",
        ]
        reference = json.loads(subprocess.check_output(cmd, timeout=60))[
            "token_ids"
        ][:8]
        with Resident(
            [
                *cmd[: cmd.index("--prompt")],
                "--spec-mode",
                "mtp",
                "--mtp-overlap",
                "--slots",
                "2",
                "--serve",
            ],
            None,
        ) as engine:
            engine.until(lambda e: e["event"] == "ready")
            engine.submit(
                "sampled", "ab", temperature=0.8, seed=42, max_new_tokens=8
            )
            engine.submit("greedy", "ab", max_new_tokens=8)
            engine.until(
                lambda _: sum(e["event"] == "done" for e in engine.log) == 2
            )
            done = {e["req_id"]: e for e in engine.log if e["event"] == "done"}
            assert (
                done["sampled"]["mtp_proposed"]
                == 0
                < done["greedy"]["mtp_proposed"]
            )
            engine.sequences({"greedy": reference}, ["greedy"])

        for flags in ([], ["--mtp-overlap", "--max-draft", "2"]):
            exercise(build, mpi, bundle, flags, reference)


if __name__ == "__main__":
    main()
