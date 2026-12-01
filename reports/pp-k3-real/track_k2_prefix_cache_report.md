# Track K2 — Route-B prefix reuse

The opt-in resident engine selects one checkpoint ID and token count on rank zero. Each rank restores its owned layers into the scheduled slot. The cache charges every rank the largest rank-local payload plus the key and index. The default is 256 MiB and eight snapshots per rank. Live slots, model weights and scratch are separate from that budget.

## Numerical contract

- **Pure attention.** The cache matches the longest shared token prefix, including a prefix inside a saved KV slice. An exact match replays the final prompt token for sampling.
- **Hybrid chat checkpoints.** The system boundary, end of prefill and completed assistant turn save recurrent convolution/history state plus the live FullAttention KV prefix. The last sampled ID is consumed before saving a complete turn when context permits. Cold and warm use the same single-row kernels.
- **Hybrid native prefill.** Add `--prefix-cache-native-prefill` for byte equality with a cache-disabled P64 prefill. The longest retained complete native chunk is restored. For 145 shared tokens with a checkpoint at 128, the engine replays 17 shared tokens. The original P64 triangular GDN solve and sequential decode can round differently.

## Verification

Local tests exercise f32 and f16 wire, slot reuse and overlapping requests, divergence, exact matches, entry/byte eviction and the final sampled row. The compact hybrid fixture runs the production GDN and FullAttention kernels over 48 and 16 layers. An independently exported mixed W4 model checks native warm vs legacy cold logits as raw bytes on two ranks.

**Local result.** Release host CTest passed 17/17, including the optional B4 multistep and tensor-parallel suites. The three component CTests passed 3/3. A separate GCC 13 x86-64 host build with `-fsanitize=address,undefined -fno-omit-frame-pointer`, `detect_leaks=1` and both sanitizers configured to halt on error passed 17/17. Zero sanitizer errors or leaks were reported. The small f32 production-kernel specializations were instrumented. The independently exported W4 DSOs were tested with the instrumented host.

The canonical tests compare full-vocabulary f32 logits through the generated sequence against a fresh cache-enabled full-prompt run. Both architectures passed the single-slot and concurrent cross-slot cases on two ranks. The native-P64 tests compare directly against cache-disabled production prefill, including aligned and ragged forks on f32 and f16 wire. In the small hybrid fixture, comparing the two different *cold execution modes* produced the same four greedy IDs but 95 different fp32 logit elements across four vocabulary rows. Select native prefill for release-logit parity.

The auxiliary source-tree lit runs, including targeted reruns with locally rebuilt tools, passed all 735 supported cases. Six cases were marked unsupported.

## Dual-K3 acceptance

**Blocked before inference, 2026-12-01.** The existing 27B gateway responded on port 8081 with one slot, f32 wire and a 28/36 layer split. It reported zero active and queued requests. The second board in its deployed host list failed SSH from the gateway with `No route to host`. Its neighbor entry on the 1 Gbit/s MPI interface repeatedly reached `FAILED`. The configured WSL SSH alias also timed out. The existing service continued running throughout preflight. A final check at 18:35 CST returned the same gateway and rank-0 process IDs, with the peer still unreachable.

The RISC-V runner was cross-compiled with four build jobs, passed guest ELF/loader checks and was staged in a separate directory on the gateway. All five kit files passed their SHA-256 checks. On-device `ldd -r` resolved the board's MPICH library and the remaining dependencies. The runner SHA-256 is `a559d9e364c4fd21cad29c26e6cdee5e0721859bdd1bb91ea4c3e2308bc04a1c`.

**Cold TTFT, warm TTFT, per-rank VmHWM/VmSwap and board output-ID differences are unmeasured.** The three-turn driver is `benchmarks/ModelBench/QwenHybridK3/bench_prefix_cache.py`. With the release tokenizer its initial prompt is 244 tokens. It records actual request and suffix lengths, full output IDs, per-rank memory samples, TTFT and exit status. It exercises release P64, canonical cold, warm turn checkpoints and warm native chunks on the same transcript. Once the second board is reachable, stage the verified kit there and use the gateway's actual 28/36 split.

## Integration

- **Track K3.** Keep token identity and the distributed admission/eviction protocol. Replace the stage's packed fp32 attention slices with retained immutable page handles and copy-on-write on append. Include the KV representation and eviction policy in cache identity, preserve the sink/retained token positions, and charge pinned physical pages. A full-prefix hit requires a compatible retained history on every rank.
- **Track K4.** Publish only after `commitPrefix` and completion of all outstanding slot writes. Keep predictor KV, shifted-token position and deferred predictor inputs consistent with the committed backbone. Keep rollback scratch private to each in-flight slot before enabling overlap with a snapshot.

## Changed files

- **Stage and index** — `runtime/include/buddy/runtime/pipeline/{Stage.h,PrefixCache.h}`.
- **Engine** — `models/deepseek_r1/pipeline/{TemplateStage.cpp,DistributedGenerate.h,ResidentGenerate.h,ResidentPrefix.h,RouteBMain.cpp}`.
- **Serving and build** — `tools/route_b_serve/server.py`, `models/deepseek_r1/pipeline/route_b/{README.md,host/CMakeLists.txt}`.
- **Tests** — `tests/Pipeline/{RouteBMock.cpp,RouteBPrefixCache.cpp,prefix_fixture/HybridConfig.h,route_b_prefix_cases.py,test_route_b_host.py}`.
- **Benchmark and results** — `benchmarks/ModelBench/QwenHybridK3/{bench_prefix_cache.py,README.md}` and this report.
