# Track K-Ultimate — unified Route B KV management

The unified runner serves two concurrent speculative requests on two pipeline ranks with prefix reuse, 256-token paged f16 KV, and either Sink or H2O eviction. Local tests compare each warm slot with an independent cold execution under the same KV policy. Physical dual-K3 measurements are deferred until the second board's network is restored. All MPI jobs in this verification ran in WSL.

## Source and protocol

Implementation merge `5f1b8b01dd7b39b1a9a2820e5fb68ba798c41c21` on `feat/route-b-kv-ultimate` joins K2 `2c4377d`, K3 `3747448`, and K4 `2336829` (implementation `a95b7da`) from the common base `0f8c496`.

- **CLI and gateway.** Both resolve a standalone `--mtp-overlap` to fixed-depth MTP and an implicit positive KV window to Sink before checking compatibility. The KV storage dtype and activation-wire dtype are independent. Host CMake defines the shared fixture roles 1, 3, 4, 5 and 6 once. Role 6 retains its predictor projection and rotary metadata.
- **Checkpoint identity.** A resident cache lives within a single model and pipeline configuration. Its namespace includes normalized KV dtype, eviction policy, window, sink and logical context. Legacy flat-attention stages retain arbitrary longest-common-prefix reuse. GDN and paged hybrid checkpoints restore a complete saved boundary. The hybrid kernel ABI serves mixed GDN/attention and attention-only layer plans.
- **Snapshot and restore.** Each paged checkpoint records shape, policy, dtype, absolute next position and initialized K/V rows in their original precision. Sink preserves the ring cursor. H2O preserves each head's chronological directory, physical row mapping and accumulated scores. The snapshot also captures GDN state and, when enabled, predictor KV. Restore allocates and validates private pages before replacing the destination slot. The LRU and sibling slots retain independent storage.
- **Speculation.** A pending verify owns its page undo log, evicted payloads, scores, GDN rollback buffers and predictor cursor on each rank. Commit retains the accepted input rows and closes the transaction on full or partial acceptance. Proposing deeper predictor tokens has its own rewind point. In cache mode DSpark advances the predictor on lookup hits so its checkpoint contains all committed inputs.
- **Publication.** Predictor row `N−1` uses the embedding of token `N`. A speculative checkpoint therefore matches `N+1` IDs and restores `N` rows. A differing lookahead ID selects an earlier checkpoint. For an overlapped completed turn the last rank sends its verified reply, rank zero applies the reply, and then rank zero issues the checkpoint command for that slot. Ranks check the budget for the key and the largest partition before allocating or broadcasting token IDs. Key allocation, reservation and capture each require all ranks to succeed before publication. Native prefill publishes complete aligned chunks. Canonical prefill also supports system, penultimate-prompt and completed-turn boundaries.

## Verification

On 2026-12-01, **106/106 CTests passed in GCC 13 Release** and **106/106 passed with GCC ASan, UBSan and leak detection** on x86-64. Neither run skipped a CTest. The sanitizer receipts contain zero sanitizer errors and zero reported leaks. The runs used the Linux MPI headers, libraries and launcher from MPICH 4.2.3. Compile parallelism was limited to four jobs.

| Registered suite | Release | ASan + UBSan + LSan |
| --- | ---: | ---: |
| Route B host and MPI | 29/29 | 29/29 |
| Pipeline and Server (62 + 12) | 74/74 | 74/74 |
| Route B Python packing and code generation | 3/3 | 3/3 |
| **Total** | **106/106** | **106/106** |

The input branches registered 17 (K2), 18 (K3) and 9 (K4) host CTests, with 26 distinct names across them. All 26 names and the three cross-track cases are present in each unified host registry. The sanitizer build used `-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer` and ran with `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` and `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`. Raw CTest output resides in `build-ultimate/host-{release,san}-test.log`, `top-{release,san}-final-test.log` and `pack-{release,san}-test.log` in the same directory. Host suite elapsed times were 442.60 seconds in Release and 503.63 seconds with sanitizers.

### Cross-track cases

- `test_route_b_prefix_paged_kv` forks a shared 256-token prefix under f16 Sink and H2O. Mixed GDN/attention and attention-only fixtures each compare three requests of three outputs with cache-off native prefill. All **8,930,520** raw float logits per build and all corresponding token IDs matched byte for byte. Negative lookups vary dtype, policy, window, sink and context independently.
- `test_route_b_overlap_paged_kv` runs a two-rank, two-slot fixture with unequal lengths. Native probes hold two pending frames at positions 255 and 263, commit different lengths in reverse order, and compare with scalar replay and the original saved checkpoint. Dense f16, Sink and H2O all gave zero state-byte differences on both ranks. The serving comparison checks token IDs and speculation statistics against one-slot synchronous generation.
- `test_route_b_prefix_overlap_paged_kv` covers two live slots, canonical and native warm hits, reuse of a verified assistant turn, a changed predictor lookahead, terminal-on-prefill requests, DSpark lookup fallback and n-gram speculation. It rejects a malformed chat and then admits a valid pair on two distinct slots. It also posts requests to the loopback OpenAI-compatible endpoint and checks returned IDs and cached-token usage. All comparisons use the same KV policy as their reference. The comparison measures cache/overlap parity within a dtype. K3's earlier f16-versus-f32 numerical measurements remain in the [K3 report](track_k3_kv_engine_report.md).

Checkpoint isolation is tested on live payloads, including H2O scores. Both configurations register the generated W4 B4 and TP fixtures. The sanitizer configuration also uses instrumented W4 fixture DSOs. The expected-failure MPI tests capture the worker diagnostic before the launcher tears down its forwarding pipes. They still require the original exception text and a nonzero job exit.

Five additional Route B Python scripts passed. The BPE check covered 35 cases and 1,026 token IDs. F32 and generated W4 hybrid fixtures each matched 32/32 greedy IDs against the pinned reference, and the f32 predictor's maximum absolute difference was 2.38419 × 10⁻⁶ across the two tested prefix lengths. The hybrid service matched 425/425 IDs across five one-, two- and four-rank partitions. The MTP service matched 94/94 IDs across full-accept and mixed-accept scenarios.

The standalone frontend Python lit suite passed all **303 x86-applicable cases**. It discovered 305 Python cases, including two that require a native RVV host (`test_buddy_rvv_vlen.py` and `test_vir_host_rvv.py`). Six cases passed on rerun after the worktree-local harness exposed the SDK's target-triple `libomp.so` and supplied Torch's optional `tabulate` dependency. Distinct-name accounting and fixture measurements are recorded in `build-ultimate/python-supplemental/lit-final.json` and `route-b-supplemental-results.json` in the same directory.

## RISC-V board kit

The archive is `build-ultimate/track-kv-ultimate-board-kit.tar.gz` (655,713 bytes). Its sibling `.sha256` file verifies the archive against the following digest.

```text
3322238e5e16e0e7894c5ee53b3808062da5f8d063239dd0120382b001d4f234
```

The kit contains the 27B RV64 production runner, runtime, all five template DSOs, unified manifest, gateway, benchmark corpus, drivers, preparation script and checksums. All 17 archived file checksums passed after extraction. The runner SHA-256 is `26376d57ea11d88834525434336936b11f0aae8218f8723fc911fc2664fcf7db`. The unified bundle ID is `65f08b07053f1143f28452e469f032e4c3324c2356f391be8d8e8121cccec247`.

All **134** weight manifest entries matched M1, including layout, length and digest, covering **31,208,607,872 bytes**. The kit reuses the installed production weights. Its preparation script verifies the actual bytes on each board before hard-linking them into a separate bundle.

Production ELF disassembly contained **26** `vfwcvt.f.f.v` and **1** `vfncvt.f.f.w` in full attention, and **30** widening and **1** narrowing instruction in the predictor. The archive's `build-receipts.json` records the first matching instruction and DSO digest for each role. On local RV64 QEMU at VLEN 1024 all five template descriptors bound, all four precision/page/Sink/H2O tests passed, and the linked production runner reached MPI rank-count validation.

## Post-recovery dual-K3 commands

After network recovery and gateway drain, stage the archive and its checksum sidecar at the same absolute path on both boards. On each board set `RELEASE` to the existing complete 27B PP release. From the directory containing the archive, run

```sh
sha256sum -c track-kv-ultimate-board-kit.tar.gz.sha256
tar -xzf track-kv-ultimate-board-kit.tar.gz
KIT=$(realpath track-kv-ultimate-board-kit)
(cd "$KIT" && sha256sum -c SHA256SUMS)
BUNDLE="$(dirname "$(realpath "$RELEASE")")/bundle-kv-ultimate"
python3 "$KIT/prepare.py" "$RELEASE" "$BUNDLE"
```

Use identical `KIT`, `RELEASE` and `BUNDLE` paths on both ranks. Rank one also needs the original embedding table. On the launch board run

```sh
"$KIT/run-benchmarks" "$RELEASE" "$BUNDLE" "$KIT/results-$(date +%s)"
```

The first matrix measures exact 1K, 4K and 8K prompts across dense f32, dense f16, f16 Sink and f16 H2O. The second compares single-slot synchronous, two-slot alternating and two-slot overlapped generation at each f16 policy. It requires warm prefix hits and compares every emitted ID to the synchronous reference. Resume the gateway with its existing service command after measurement. Hardware throughput, latency, memory and swap results remain pending. The [kit instructions](../../benchmarks/ModelBench/QwenHybridK3/ultimate_kit/README.md) and the archived copy document the same commands.
