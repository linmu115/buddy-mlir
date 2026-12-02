"""Two-rank Q8_0 cold restart with chunked prefill and batched decode."""

import sys
import tempfile
from pathlib import Path

from test_route_b_batch_chunk import (
    request,
    run_server,
    verify_projections,
    widths,
)
from test_route_b_unified_kv import make_bundle


def check(build, mpi, root):
    bundle, _, vocab = make_bundle(root, build)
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
        "--kv-dtype",
        "q8_0",
        "--kv-context",
        "1024",
        "--kv-evict",
        "h2o",
        "--kv-window",
        "64",
        "--kv-sink",
        "3",
    ]
    combined = [
        "--decode-batch",
        "2",
        "--prefill-chunk",
        "256",
        "--thp",
        "--pin-cores",
        "--spin-us",
        "10",
        "--use-tcm",
        "--prefix-cache-native-prefill",
        "--prefix-cache-disk-mb",
        "4",
        "--prefix-cache-dir",
    ]
    common = "abcde" * 16
    seed = request("seed", common, "first", 1)
    active = request("active", "isolated", "x", 9)
    long = request("long", common, "cab1" * 150, 5)
    ref, _ = run_server(base, root / "reference", 1, vocab, [[active], [long]])
    assert len(ref["active"]) == 9 and len(ref["long"]) == 5
    assert ref["active"][0][1] != ref["long"][0][1]

    cache = root / "cache"
    _, events = run_server(
        base,
        root / "writer",
        2,
        vocab,
        [[seed]],
        [*combined, cache],
        with_logits=False,
    )
    (admission,) = [e for e in events if e["event"] == "accepted"]
    assert admission["cached_tokens"] == 0, admission
    shards = {p.name: p.read_bytes() for p in cache.glob("*.bpkv")}
    assert len(shards) == 2, shards.keys()

    # A new process starts with an empty RAM cache on both ranks. Repeat with
    # each rank's original shard damaged in turn to check collective rollback.
    readers = [(cache, None)]
    for index, damaged in enumerate(sorted(shards)):
        directory = root / f"damaged-{index}"
        directory.mkdir()
        for name, data in shards.items():
            if name == damaged:
                data = data[:-1] + bytes([data[-1] ^ 1])
            (directory / name).write_bytes(data)
        readers.append((directory, damaged))
    for index, (directory, damaged) in enumerate(readers):
        trial = root / f"reader-{index}"
        got, events = run_server(
            base,
            trial,
            2,
            vocab,
            [[active, long]],
            [*combined, directory],
            projection_trace=True,
        )
        assert got == ref, ("token or full-vocabulary logit mismatch", damaged)
        accepted = [e for e in events if e["event"] == "accepted"]
        assert [(e["req_id"], e["cached_tokens"]) for e in accepted] == [
            ("active", 0),
            ("long", 0 if damaged else 64),
        ], accepted
        chunks = [
            (i, e["begin"], e["end"])
            for i, e in enumerate(events)
            if e["event"] == "prefill_chunk" and e["req_id"] == "long"
        ]
        start, end = accepted[1]["cached_tokens"], accepted[1]["prompt_tokens"]
        assert [(a, b) for _, a, b in chunks] == [
            (a, min(a + 256, end)) for a in range(start, end, 256)
        ], chunks
        assert len(chunks) >= 3 and events.index(accepted[1]) < chunks[0][0]
        for (i, _, _), (j, _, _) in zip(chunks, chunks[1:]):
            assert any(
                e["event"] == "token"
                and e["req_id"] == "active"
                and not e["is_prefill"]
                for e in events[i + 1 : j]
            ), (i, j)
        groups = widths(events)
        assert groups[2] and max(groups) == 2, groups
        verify_projections(trial / "projections", groups)
        print(
            f"damaged={damaged} restored={start} chunks={chunks} "
            f"M=2 groups={groups[2]} exact IDs/logit rows=14 x {vocab}",
            flush=True,
        )


if __name__ == "__main__":
    host_build, mpiexec = Path(sys.argv[1]).resolve(), sys.argv[2]
    with tempfile.TemporaryDirectory(dir=host_build) as directory:
        check(host_build, mpiexec, Path(directory))
