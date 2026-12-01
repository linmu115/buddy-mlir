# Track K3 long-context KV engine

The 27B runner and five hybrid template DSOs cross-built from the M1 configuration. Full attention now allocates KV in 256-token pages. The default remains f32. The f16 mode stores half as many payload bytes at the same page count. The sink and H2O policies bound each layer's retained KV and attention scan length at the configured window.

The independent W4 fixtures preserved 96/96 greedy choices. Their largest f16-versus-f32 raw-logit difference was 0.585936, above the requested 0.01. The separate kernel fixture met the tolerance, and an independent half-rounding oracle reproduced the W4 outputs exactly. The second physical rank was unreachable, so the silicon matrix remains open.

## Real dual-K3 benchmark

**Blocked before the first inference.** At 19:17 China Standard Time on 2026-12-01, after the final local gates, the launch board could read the deployed MPI host list and its own interface was up. SSH to the second listed rank failed both through the configured jump host and directly from the launch board. The launch kernel reported failed neighbor resolution for that peer on the configured MPI interface. The existing gateway remained listening on port 8081. Its health response reported zero active and queued requests and an SSH error when reading rank 1 memory. No benchmark job or service stop was issued.

| Exact prompt tokens | f32 dense | f16 dense | f16 H2O, W=1024, S=4 |
| ---: | --- | --- | --- |
| 1,024 | No run | No run | No run |
| 4,096 | No run | No run | No run |
| 8,192 | No run | No run | No run |

Attention ms/token, end-to-end decode tokens/s, peak RSS and sampled VmSwap on both ranks, held-out perplexity and greedy continuations are all pending. There are no silicon speedup or quality figures for this revision.

## Local verification

- The final Route B host CTest suite passed **18/18 in release (321.99 s)** and **18/18 under ASan + UBSan with leak detection (354.90 s)**. Both runs completed with zero skips and zero sanitizer suppressions. The cases include legacy MPI and loader tests, real generated W4 mixed-layer speculation and tensor-parallel fixtures, and the new CLI, teacher-forcing, precision, page, sink and H2O tests.
- All **74/74** top-level x86 CTests passed independently in release and under ASan/UBSan with leak detection. These cover the 62 general pipeline and 12 server cases. The three Route B Python packing and code-generation CTests also passed.
- On 864 rows across deterministic test sequences, the maximum absolute logit difference between f16 and f32 KV was **0.0000241324**. The maximum hidden-state difference was **0.0000397116**. All top-1 choices matched across 13 distinct winning IDs. Paged f32 also matched the original contiguous f32 oracle on the fixture.
- **End-to-end numerical exception.** A separate two-rank, generated W4 B4 fixture compared 24 greedy steps at each of two natural-text prefixes on the same f32 wire. All 48 choices matched. Across 11,919,360 raw LM-head logits, the maximum absolute differences were **0.034423828125** at 64 tokens and **0.5859355926513672** at 260 tokens. Both exceed 0.01 and occurred on the first output after prefill. For the following 23 decode rows the maxima were 0.000152588 and 0.000122071. Repeating f32 against f32 gave byte-identical raw traces. This speculative-decoding fixture sets four head weights to 32 and the other head outputs to zero.
- A second seeded W4 checkpoint with an ordinary projection head and a two-stage pipeline gave maximum raw-logit differences of **0.08410984** at 64 tokens and **0.00177395** at 260 tokens, again with 48/48 identical choices. The two W4 fixtures together matched **96/96** greedy choices. On the amplified B4 fixture at 260 tokens, projecting the captured hidden vectors with the source dense head gave a difference of 0.096506 at the worst token. The W4 head increased that difference to 0.585936. The requested end-to-end raw-logit tolerance therefore remains unmet on the identified sequences.
- An independent oracle rounded each K/V element through native IEEE binary16, widened it back into f32 pages and ran the original f32 dot and value loops with the same W4 objects. The oracle matched the f16 path **bit for bit on 23,838,720 raw logits and 12,288 normalized hidden elements** across both models and both prefix lengths. These comparisons locate the observed differences in binary16 rounding propagated through the model.
- Dense growth covered 16,384 positions. Rollback at the 256-token boundary freed the rejected page. Dense, sink and H2O replay tests compared retained positions, live payloads and scores with scalar replay. Sparse tests independently calculated each KV head's attention mass and retained rows.
- On a two-rank native W4 fixture with a compiled context of 256, a 316-token prompt using f16 H2O (W=8, S=2) produced the same 33 IDs with ordinary greedy decoding and depth-three MTP. MTP proposed 84 tokens in that run.
- A request through the HTTP gateway with f16 H2O returned four generated tokens after a 553-token prompt on a fixture compiled for 512 positions. The gateway advertised the selected logical context of 640.
- RISC-V emulation at VLEN 1024 passed all four precision, page, sink and H2O tests. The linked production runner entered CLI argument validation, and a separate immediate-binding probe loaded all five production DSOs and checked their descriptors and KV entry points.

### Production artifact receipts

- Full-attention DSO SHA-256 `bb25cc12d8b2559248c9af6acb39c42abcdf54ddbf8be7a5fff17db6d75e6f68`. Disassembly contains 26 static `vfwcvt.f.f.v` instructions and one `vfncvt.f.f.w`. The MTP predictor contains 30 and one respectively.
- Bundle ID `4906c049a57304819ea8ab99d8ae3e9f33ab76d2eeb10977574ae6439ef1b451`. All 134 weight manifest entries match the original M1 entries, covering 31,208,607,872 bytes. The formatted-source rebuild reproduced the template binaries byte for byte.
- The runner, DSOs, receipt manifest, corpus, harness and a preparation script for a separate benchmark bundle are assembled in the local build artifact `build-track-k3/track-k3-board-kit.tar.gz`. Its SHA-256 is `e436be70a3017ed43a8f03d6ae77b1f21f155a61de1f89cc5503249714479041`. The kit does not require changes to the installed server bundle.

The final build logs are `build-track-k3/release-verified-test.log`,
`san-verified-test.log`, `toplevel-release-all.log`, `toplevel-san-all.log`
and `pack-tests.log` in that build directory. Raw precision comparisons and
the independent oracle are recorded under `build-track-k3/relink/fixtures/`.

## Memory accounting

The model has 16 full-attention layers, four KV heads per layer and 256 elements per head. Per retained token, one stream uses `2 × 16 × 4 × 256` elements for K and V combined. These are calculated backbone page-payload sizes across both ranks at exact page boundaries, excluding GDN state, predictor state, weights, scratch, metadata and allocator overhead.

| Tokens appended | Dense f32 payload | Dense f16 payload | f16 sink or H2O payload, W=1024 |
| ---: | ---: | ---: | ---: |
| 1,024 | 128 MiB | 64 MiB | 64 MiB |
| 4,096 | 512 MiB | 256 MiB | 64 MiB |
| 8,192 | 1,024 MiB | 512 MiB | 64 MiB |
| 16,384 | 2,048 MiB | 1,024 MiB | 64 MiB |

## Measurement protocol

Use one PP stream, the same 0–20 / 20–64 layer split, eight workers per rank, and the same f16 activation wire in every comparison. The three exact prompt lengths end at the same token in *Alice's Adventures in Wonderland*. The deployed tokenizer produced 41,897 corpus tokens. The next 32 corpus tokens are teacher-forced and scored on their true prefixes. The harness then collects up to 17 greedy outputs, logs their IDs and decoded text, and measures inter-token intervals after the first greedy output. Full-attention time sums the two stages' scans at exactly the measured decode positions. Per-rank VmHWM supplies peak RSS. VmSwap is sampled at every frame and at process exit.

Each case runs in a fresh MPI job. The default second repetition reverses policy order. An optional fourth mode measures f16 sink-only at the same W/S. The harness and launch flags are described in the [benchmark README](../../benchmarks/ModelBench/QwenHybridK3/README.md).

## Merge notes

- **K2 prefix caching.** Its existing flat-f32 checkpoint visitor needs a paged-cache adapter. A checkpoint must preserve dtype, policy, budget, absolute next position and each head's retained K/V, positions and H2O scores. Clone or share immutable pages with copy-on-write, and retain GDN snapshots at the matched boundary. Include the KV configuration in cache identity. Test restoring into another slot, then decode through an eviction and compare against replay.
- **K4 speculative overlap.** A verifier starts a transaction before its first speculative row and closes it for every accepted length, including full acceptance. Predictor drafts have their own rewind point. Overlap on the same slot needs isolated speculative state or serialized ownership of its pages, eviction metadata and GDN snapshots. Verify a rejected suffix across page 256 and across a full sparse window on both PP ranks.

## Changed files

The kernel, stage, loader interface and entry-point changes are in
`HybridKernel.cpp`, `PagedKV.h`, `TemplateStage.cpp`, `TemplateBundle.h`,
`RouteB.h`, `RouteBMain.cpp`, `MtpGenerate.h` and `build_route_b_hybrid.py`.
Shared prompt allocation and instrumentation changes are in
`DistributedGenerate.h`, `ResidentGenerate.h`, `PipelineGenerate.h` and
`KVEvaluation.h`. The gateway forwards KV options in `tools/route_b_serve/server.py`.

The tests are in `tests/Pipeline/RouteBKVEngine.cpp`,
`tests/Pipeline/kv_engine/HybridConfig.h`, `tests/Pipeline/test_route_b_kv_cli.py`,
`tests/Pipeline/test_route_b_host.py` and the Route B host `CMakeLists.txt`.
The benchmark and usage instructions are in
`benchmarks/ModelBench/QwenHybridK3/bench_kv.py`, its README and the Route B README.
