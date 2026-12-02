# BJ47 Ultimate v2

Merge `0b5c2734987914b30c380e8f2b2bb56236fd6268` has parents R1
`48b1a0f` and R2 `ce8ec6c`. Both descend from K-Ultimate `bd1e472`.
Commit `a69c72aed421243fdfcfa181d8734a79ee551186` adds the combined CTest.

## Merge decisions

- Resident and MTP admission emit one acceptance after initial restore.
  Its `cached_tokens` is the cursor agreed by all ranks. Subsequent quanta
  resume the same cursor. MTP retains its shifted predictor lookahead.
- In batched attention, each row supplies its own slot, KV handle, absolute
  position and rotary inputs. Each paged handle selects f32, f16 or Q8_0
  dispatch. GDN leases a TCM tile for the selected slot and head, then
  copies state back to the owner. The scalar and verifier paths retain a
  single tile across rows of the same head.
- The gateway and runner expose both tracks' switches. Persistent keys
  include the opt-in decode width and prefill quantum. The default scalar,
  unsliced pair keeps the R2 key format. Cross-slot batched greedy decode
  and speculative MTP use their respective schedulers.
- Host CMake retains every parent registration. The combined case is
  unconditional in a native test build.

## Combined restart gate

`RouteBUnifiedBatchChunkQ8Restart` launches separate two-rank writer and
reader processes. Both use Q8_0 KV, H2O (window 64, sink 3), a 4 MiB
disk cache, native prefill, M=2, quantum 256, THP, core pinning, a 10 µs
spin and TCM opt-in. The sequential oracle uses one slot, the same Q8_0
and H2O policy, and unsliced prefill.

| Fresh reader | Restored tokens | Prefill intervals for the 709-token request | Two-row decode groups |
| --- | ---: | --- | ---: |
| Both shards intact | 64 | [64,320), [320,576), [576,709) | 4 |
| First shard damaged | 0 | [0,256), [256,512), [512,709) | 4 |
| Other shard damaged | 0 | [0,256), [256,512), [512,709) | 4 |

Each reader matched the oracle on all 14 IDs and all 14 full logit rows
(248,070 float32 values per row). The test checks the SHA-256 of each row,
one admission per request, decode progress between slices, and projection
counts from the layer and LM-head kernels. The intact case verifies a disk
restore after restart. The damaged cases verify collective recomputation.

Additional targeted runs exercised the two merge boundaries independently.

- With four resident requests and M=4, a fresh two-rank process restored
  64 rows and issued four four-row decode groups. All 35 IDs and full
  logit rows matched scalar execution. Changing only the decode width or
  only the quantum yielded a cache miss and the same 35 rows.
- Under ASan/UBSan with leak detection, two-rank overlapped MTP restored
  64 rows, continued from that cursor across three slices, and matched
  the synchronous reference on all 17 IDs, proposal counts, acceptance
  counts and prefix histograms. Damaging either shard produced one
  acceptance per request with zero cached tokens and identical generation.
- Six direct M=2/M=4 GDN calls rotated distinct states through every lane
  with mock TCM enabled. Across 20 lane executions, scalar and batched
  outputs and both state buffers were byte-identical. The selected state
  reached the leased tile in every rotation, and all leases were released.
- Gateway launch inspection covered f32 and Q8_0 batching and f16 overlapped
  MTP. Every supplied scheduling, cache and worker option appeared exactly
  once with its expected value.

## RV64 board kit

Packaging commit `4a44992effbe28196f0a6c60ae02acaa1efc389b` supplies the
[post-recovery runbook](../../benchmarks/ModelBench/QwenHybridK3/ultimate_kit/README-v2.md),
driver and verifier. The archive is
`build-ultimate-v2/track-ultimate-v2-board-kit.tar.gz` (1,995,785 bytes).
Its SHA-256 is
`045aae8fd46cd71c42106e2fd443a31edbb5cf3d2a0e4a6c503f38adabf49a28`.
The sibling `.sha256` file and all 15 checksums inside the extracted archive
passed. The kit contains the RV64 GCC production runner, component runtime,
embed, LM head, GDN, full-attention and MTP DSOs, manifest and benchmark tools.

The regenerated bundle ID is
`4b4f9e5240299e147f9784323328ca9f6ee95085892ad54fdfb19fe36e1fe980`.
All 134 weight records matched the M1-tracked manifest, including path,
layout, size and SHA-256, for 31,208,607,872 bytes. Deployment reuses
the installed M1 weights. The preparation script hashes each on-board
payload before linking it into the new bundle.

Linked RV64 disassembly shows eight SpacemiT IME `smt.vmadot.hp`
instructions apiece in GDN, full attention and the predictor. Full
attention and the predictor each contain two `vsext.vf4` instructions
and one `vfncvt.f.f.w`, plus 26/30 `vfwcvt.f.f.v` and 30/34 ordered
`vfredosum.vs` instructions, respectively. GDN imports both TCM lease
hooks. Symbol checks cover the batched head and both layer entrypoints.

QEMU measured VLEN 1024, eagerly bound the runtime and all five
production DSOs, resolved their declared symbols, and read all five ABI 2
descriptors (width 5,120, vocabulary 248,320, context 4,096).
The production runner bound its dependencies, parsed the unified flags
and manifest, and returned the expected rank-count diagnostic when
launched as one rank with a two-rank partition.
The same runner extracted from the archive also exited successfully under
QEMU on a freshly cross-compiled four-layer fixture. For the 53-token
chat prompt `ab`, Q8_0 with THP, pinning, spin and TCM produced free
greedy IDs `[101, 102, 103, 100, 101]`, byte-for-byte identical to the
native JSON response. This execution used fixture weights. The 27B check
covered the production ELFs, descriptors, instructions and weight manifest.

A local two-rank rehearsal exercised the packaged preparation, wrapper and
benchmark driver using a four-layer fixture and the production tokenizer.
Cold admissions restored 0/0 tokens. Across a process restart, the two
slots restored 512/640 tokens of 523/647-token prompts. All 64 output IDs
matched the one-slot reference. The physical dual-board benchmarks await
recovery of the second board.

## Local x86-64 CTest gates

| Suite | GCC Release | GCC ASan + UBSan + LeakSanitizer |
| --- | ---: | ---: |
| Route B host (K-Ultimate + R1 + R2 + unified restart + W4 + TP) | 39/39 (87.37 s) | 39/39 (130.12 s) |
| Top-level Pipeline & Server | 74/74 (18.94 s) | 74/74 (17.15 s) |
| Python packing & code generation | 3/3 (36.87 s) | 3/3 (35.80 s) |
| **Total** | **116/116** | **116/116** |

Zero skipped tests, zero sanitizer errors, and zero reported memory leaks
(\`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1\`,
\`UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1\`). No SSH connection or
board probe was performed; dual-K3 silicon benchmarks remain deferred until
\`K3-018\` recovers.
