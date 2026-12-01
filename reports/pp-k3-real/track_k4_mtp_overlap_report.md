# Track K4 · Overlapped 27B MTP on two PP ranks

Implementation commit `a95b7da244cabf2d1feae91d428fd2be95dff583` on `feat/route-b-mtp-overlap`, based on `0f8c4963c1212a6e893cbe4b73907516b5e84346`.

**Host verification passed. Dual-board acceptance is blocked on rank 1 connectivity.** At 19:12 CST on 2026-12-01 the launch board returned `No route to host` for its configured peer and showed a failed neighbor entry on the 1 Gbit/s MPI interface. The WSL SSH route to the peer also timed out. The original 8081 listener and rank-0 process remained in place. Its health endpoint reported zero active requests, zero queued requests and a failed rank-1 memory probe. No K4 inference ran on either board.

## Dual-K3 results available

| K=2, 28/36 layer split | Aggregate decode tok/s | Output-ID comparison | Peak VmSwap, rank 0 / rank 1 | Evidence |
|---|---:|---|---|---|
| 1 slot, synchronous | 2.4947 | 306/306 matched the scalar oracle | 0 / 0 KiB | Prior PP Ultimate f32 winner receipt, two repeats, read back on the launch board |
| 2 slots, alternating | ~1.81 | Unmeasured in K4 | Unmeasured in K4 | Historical figure supplied in the track brief |
| 2 slots, overlapped | Unmeasured | Silicon parity pending | Unmeasured | Target 4.0–4.8 tok/s |

The historical figures use earlier workloads. The K4 comparison runs the same prompt pair on all three configurations and calculates aggregate throughput from a common clock. Hardware speedup, transfer hiding and zero-swap acceptance await this comparison.

## Execution and correctness

Pass `--serve --slots 2 --spec-mode mtp --max-draft 2 --mtp-overlap` to the two-rank PP executable. The HTTP gateway accepts the same slot and speculation flags and supplies `--serve` itself. Without the overlap flag the alternating path remains available. A one-slot request follows the synchronous path.

Rank 0 posts a verify command and a reply receive, runs its local layers for A, sends A's activations with `MPI_Isend` and can immediately launch B. Rank 1 preposts a per-slot activation receive, runs its layers and head, commits the verified prefix and produces the next proposal. Shifted predictor inputs are gathered locally from a read-only mapping of the bundle embedding table. Rank 1 returns the slot ID, position, accepted and committed counts, emitted IDs and next draft. Rank 0 applies the reply to the corresponding slot before launching its next verify. Admission and prefill still synchronize the two ranks.

Both ranks index live GDN/KV state and pending GDN rollback snapshots by slot. The activation and reply buffers live through MPI completion, including when the backbone reuses its output scratch. At width 5,120 each activation row is 10 KiB on f16 or 20 KiB on f32. A full K=2 verify sends three rows, or 30/60 KiB respectively. The overlap benchmark requires the original embedding table to be readable on rank 1.

## Local x86-64 evidence

| Route B host configuration | CTest | Elapsed |
|---|---:|---:|
| GCC 13 release, matched MPICH 4.2.3 | 9/9 passed | 79.51 s |
| GCC 13 ASan + UBSan, leak detection enabled, halt on first error | 9/9 passed | 124.82 s |

All nine registered tests ran in each build. Six cover the existing loader, local stage, MPI ranges, wire, batching and serving. Three cover K4. The original export-dependent B4 and TP suites require separate W4 bundles absent from this isolated checkout. Their six tests were unregistered. The K4 tests build their own native fixtures, including instrumented production stage and kernel code in the sanitizer build.

- A two-rank rendezvous inside the verify kernels required rank 0 to enter B's verify before rank 1 could leave A's. This passed for K=1, K=2 and DSpark on both wire precisions, with both embedding precisions. Both slots matched independent single-slot token IDs and acceptance statistics. The synthetic fixture covered every K=2 accepted prefix, EOS inside a verify, unequal prompt and generation lengths, slot reuse, EOS on prefill and draining queued requests on shutdown.
- The native hybrid fixture held two tentative verifies open on each rank, committed different prefixes, and compared all GDN and KV bytes to separate scalar replays. Both ranks reported zero cache-byte and shifted-embedding-byte differences on each wire. The public CLI emitted 21 and 15 tokens for the two test slots, with zero token differences on both wires.
- A separately compiled executable from the exact parent commit supplied an independent regression oracle. Two prompts produced 31 and 25 tokens in each of six combinations (K=1, K=2 and DSpark on f32 and f16). All 336 reference IDs and the per-request speculation counters matched the parent alternating, candidate single-slot and candidate overlap runs.
- The initial distribution MPI launcher started singleton communicators. Final tests used a worktree-local matched launcher, headers and library, with a two-rank communicator probe. The sanitizer run used `-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer` and `detect_leaks=1`. No sanitizer errors or leaks appeared in the final suite.

In the verification checkout the logs are `build-k4/opt-final-ctest.log` and `build-k4/asan-ctest.log`. Full per-prompt IDs and prefix histograms are in `build-k4/evidence/parent-parity.json` (SHA-256 `dceb1e06e4e9863741d86aa99fef7c62aaf3ee5b3de323ad6cbaab8f85fb0097`).

## Board handoff

The cross-compiled baseline and candidate, their rank wrappers, the benchmark driver and checksum inventory are in `build-k4/kit`. The launch board has the verified kit in `~/route-b-k4/17c46f6ac46202a3`. Both executables passed on-device `ldd -r` with the deployed MPICH library. Baseline SHA-256 is `3de8f706d7cc53346780140293c251ee900e789947c11312ce93a3b2a5f9a198`. Candidate SHA-256 is `ee03b379d3a20d045f0eb770418bcda40220adec11a86a63df0ee8499858609b`.

Once the peer is reachable, stage the same checksum-verified kit at the same path on rank 1, verify its release embedding table, and drain the gateway. Use the existing 27B PP release on both boards. Run from the launch board with `RELEASE` set to the absolute PP release directory, and restore the gateway with its existing `~/start_27b_server.sh` after the benchmark.

```sh
kit="$HOME/route-b-k4/17c46f6ac46202a3"
mpi=$(cat "$RELEASE/mpiexec.path")
hosts=$(cat "$RELEASE/k3-hosts")
export PATH="$(dirname "$mpi"):$PATH"
python3 "$kit/bench_mtp_overlap.py" \
  --release "$RELEASE" --hosts "$hosts" --mpiexec "$mpi" \
  --vlen-probe "$RELEASE/vlen" --baseline-binary "$kit/rank-baseline" \
  --binary "$kit/rank-candidate" --output "$kit/results-$(date +%s)" \
  --ranges 0:28,28:64 --wire f32 --tokens 32 --repetitions 2
```

The driver warms each case, runs each prompt separately on the original single-slot binary, then submits the pair concurrently on the original alternating and new overlapped binaries. It reverses the order of the two-slot cases on the second repetition. It compares complete IDs and lengths, validates distinct live slots, and samples the two resident processes' VmSwap every 0.5 s. Each case saves raw samples, per-slot token IDs, timings, acceptance statistics and the MPI exit status. The common decode window starts at the last first-token event and ends at the last completion on rank 0. End-to-end rates also include admission and prefill.

## K2 + K3 + K4 integration

A Git tree merge against K2 `2c4377df` reported conflicts in `RouteBMain.cpp`, `server.py` and the shared `tests/Pipeline/prefix_fixture/HybridConfig.h`. Combine the CLI and gateway flags, normalize the standalone overlap flag before K2 checks prefix-cache compatibility, retain the fixture's predictor specialization, and deduplicate the host CMake role targets for 1, 3, 4, 5 and 6. CMake merged textually but the role declarations need reconciliation.

At the time of the merge inspection the K3 KV-engine branch still pointed to the common base `0f8c4963`. The following are integration requirements for its eventual changes. Retain slot identity and the verified logical position across page allocation, rollback, snapshot and eviction. Publish reusable prefix state only after both ranks have committed the frame. Shared pages need copy-on-write before append, and predictor KV and deferred DSpark inputs need the same committed-token boundary as the backbone. Keep combined cache/overlap modes gated until the byte-level rollback and token-parity tests pass on their combined storage representation.
