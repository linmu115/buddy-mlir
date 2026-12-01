# Track R1 — multi-slot W4 decode and interleaved prefill

Route B can now run one greedy projection across two, three or four independent decoding slots, and yield to decoding slots during long prompt admission. The opt-in settings are `--decode-batch 2|4` and `--prefill-chunk 256|512`. Defaults are 1 and 0. Both the resident executable and the HTTP gateway accept the options. All executions reported here used local x86-64 Linux. Dual-board latency, throughput and LPDDR5 traffic await hardware recovery.

## Execution and compatibility

- The scheduler takes up to the configured number of ready slots in queue order. On the first PP rank it gathers the current input IDs. Each rank reconstructs the ordered rows using the slot map and its local committed cursors. A PP hop carries one packed activation payload, with the chosen f32 or f16 wire conversion. A single ready slot takes the original scalar path immediately.
- Each layer receives a row-specific absolute position and either flat state pointers or a paged KV handle. Q/K/V and O, GDN input and output projections, gate/up/down and the LM head operate on the group. Each row updates its own RoPE, causal attention, H2O scores, GDN convolution and recurrent state. The final rank samples each logits row using its slot's sampler and token limit. EOS releases only the completed slot.
- The prefill cursor tracks the next logical token and native frame. After each scheduling quantum, all ready decoding slots get a turn before the next slice. Native mode preserves frame shapes and valid-row counts. Canonical prefix mode preserves its rowwise execution order. Each slot restores at admission and continues from that position across yields. The same quantum works with synchronous or overlapped speculative verification. Cross-slot projection batching uses ordinary greedy decode.
- New layer and head symbols are additive. The host resolves the multi-slot capability before announcing readiness when batching is enabled. Existing hybrid packs can use the defaults; enabling the new batch path requires regenerated template DSOs and their matching index. Weight payloads and packed layouts are reusable.

## Evidence of shared work and numerical parity

The mandatory `BatchedDecode` CTest compares each emitted token and a SHA-256 over every float32 vocabulary row against a one-slot run. A projection counter in the tiny hybrid specialization independently checks actual projection calls against scheduled widths. On one and two ranks the five uneven requests yielded 35 matching rows per batch setting. At width 4 the scheduler issued five four-row groups, one three-row group and two two-row groups. A queued request reused a released slot while another request continued. Three requests stopped early on a sampled model stop ID in each rank configuration.

`BatchedDecodeW4` uses the production exporter, packed W4G32 weights, three GDN layers, one full-attention layer and a 248,320-way output head. Across both rank counts and both configured widths, 80 complete logits rows matched the scalar reference byte for byte, covering 19,865,600 float32 values. Tests used paged f16 KV with H2O and a 17-token window. A separate direct DSO check compared every layer's hidden output and state at distinct positions. At widths 2, 3 and 4 it compared 161,792, 242,688 and 323,584 state floats respectively, all bit-identical.

For the 27B shapes, an inspection of generated MLIR covered 36 combinations of projection and row count. Each plain W4 strip/group loads 16 packed vectors and one scale vector for all M row accumulators. Fused gate/up loads 32 packed vectors and two scale vectors for the two projections across all M rows. The 5120-to-248320 two-row head uses a dedicated shared-load specialization for independent slots. These counts describe the emitted loops. No silicon traffic counters were sampled.

## Evidence of decode progress during admission

The `ChunkedPrefill` CTest checks the raw rank-zero JSONL stream. Each listed interval is a completed half-open range in the long prompt. The test requires a non-prefill token event from the active request between every adjacent pair of intervals, verifies continuous suffix coverage, and checks both requests against their one-slot monolithic references.

- **Cold, 2,145 tokens, quantum 256.** The first two slice events were event 5 for `[0,256)` and event 7 for `[256,512)`. Event 6 emitted the active request's decode step 1. Events 8, 10, 12, 14, 16, 18 and 20 emitted the next seven steps before the last slice ended. All 19 IDs and all 19 full logits rows matched.
- **Warm native prefix, two ranks, quantum 512.** A 256-token hit left four slices, starting with `[256,768)` and ending with `[1792,2145)`. Three intervening active decode steps and all 19 output rows matched their references.
- **Warm canonical prefix, two ranks, quantum 256.** The first slice was `[290,546)`, starting at the exact unaligned hit. Seven decode steps were emitted between the eight suffix slices. All 19 output rows matched.
- **Speculative overlap, two ranks, quantum 512.** The active slot emitted between all five slices. The test compared IDs, proposals, acceptances and their histograms against synchronous reference generation. Separate f32/f16 transport cases checked committed state and call ordering.
- **Independent original runner.** A source archive of `bd1e472` built the original host and five original B4 template DSOs in the R1 build directory. Fourteen weight payloads had identical digests. Thirteen runs compared original and updated scalar/default scheduling, four live slots, opt-in width 4, and warm-cache chunking. The 20-row ordinary workload had the same token and complete-logit digest on one and two ranks, `33a1d22421d979758512d256aa3f02ef55fce96e79c819ad7385514cdfcbe198`. On PP=2, the W4 prompt restored 192 of 897 tokens, then processed `[192,448)`, `[448,704)` and `[704,897)`. The two warmup samples and 19 workload samples matched the original monolithic runner, digest `067efabfcbfb759494361860f41f6e54dd7dd7d4a111540b89f8912a20e3ea5f`.
- **HTTP streaming.** Four concurrent OpenAI-compatible SSE requests to a two-rank W4 gateway with width 4 and quantum 256 used four distinct slots. All 30 token IDs, step sequences and four terminal `[DONE]` markers matched a sequential one-slot run.

## Local gates

**109/109 Release and 109/109 ASan + UBSan + LeakSanitizer CTests passed.** Both runs completed with zero skips. The final sanitizer CTest transcripts and raw logs contained zero reported sanitizer errors and zero reported leaks.

| Suite | GCC Release | GCC ASan + UBSan with leak detection |
| --- | ---: | ---: |
| Route B host, including generated W4 and TP fixtures | 32/32 (261.65 s) | 32/32 (368.95 s) |
| Pipeline and Server | 74/74 (23.66 s) | 74/74 (29.38 s) |
| Python packing and code generation | 3/3 (30.80 s) | 3/3 (30.34 s) |

The host registry contains the 29 K-Ultimate CTests plus `BatchedDecode`, `ChunkedPrefill` and `BatchedDecodeW4`. The other registries contain 62 pipeline cases, 12 server cases and 3 Python packing/code-generation cases. Release and sanitizer registries have the same 109 distinct names.

GCC 13 compiled the host and ordinary C++ fixtures, using `-O3 -DNDEBUG` for Release. The sanitizer host used `-O1 -g0 -DNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer` and non-PIE executables. The production kernel exporter lowered MLIR with the Linux LLVM SDK. Its sanitizer build linked the generated DSOs against the GCC ASan and UBSan runtimes. Inspection verified ASan memory checks and UBSan handlers in all 21 B4, TP source and TP shard sanitizer DSOs. The top-level server's two LLVM-dependent JSON translation units and the fixture packer matched the installed SDK's no-RTTI ABI. Test jobs used native MPICH 4.2.0 and leak detection without suppressions.

To register the same host suite, point `B4` at the four-layer mixed W4 manifest and `TP_SOURCE` and `TP_BUNDLE` at the matching two-way fixture. Generate sanitizer versions of these fixtures for the sanitizer run. The historical multistep case uses the tokenizer, vocabulary and chat-template digests recorded in the production Route B index.

```sh
cmake -G Ninja -S models/deepseek_r1/pipeline/route_b/host -B "$HOST_BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ \
  -DBJ47_SPEC_TEST_BUNDLE="$B4" -DROUTE_B_TP_SOURCE="$TP_SOURCE" \
  -DROUTE_B_TP_BUNDLE="$TP_BUNDLE"
cmake --build "$HOST_BUILD" -j 2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ctest --test-dir "$HOST_BUILD" -j 2 --output-on-failure
```

For a fresh sanitizer build directory add `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"`, `-DCMAKE_CXX_FLAGS_RELEASE="-O1 -g0 -DNDEBUG"` and `-DCMAKE_EXE_LINKER_FLAGS=-no-pie`. All CMake builds and CTest invocations used `-j 2`. Main builds and W4 fixture compilation shared a lock.

The local receipts are under `build-r1/logs/`. The independent baseline receipt is `build-r1/baseline/receipt.json` (SHA-256 `4e87f8a1d5f7f215e2bd9b01d7f6a9516e372b40754d287f0bed6c689653ff8b`).

## Integration with Track R2

R1 starts at `bd1e472`. At handoff, the local R2 branch ref also pointed to `bd1e472db0a0`. The main shared edit sites for a storage or precision change are `RouteBMain.cpp` option and plan identity handling, `TemplateStage.cpp` weight binding, the hybrid exporter, and the host CMake test list. Preserve the merged decoder's per-slot state and packed multi-row projection calls when adding another weight source. Keep precision-specific symbols paired with the receipts of their generated DSOs. Run the merged host matrix with the W4 and TP fixture options set, then add equivalent scalar-versus-multi-row checks for any new R2 format that advertises batch support.
