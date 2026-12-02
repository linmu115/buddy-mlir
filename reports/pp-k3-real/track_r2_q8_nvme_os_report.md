# Track R2 · Route B KV storage, Linux workers and prefix persistence

Branch `feat/route-b-q8-nvme-os` starts at `bd1e472`. All measurements below
use local fixtures. Physical A100 TCM latency, NVMe throughput, huge-page
residency, TLB misses and 27B model quality/throughput await board measurement.

## KV storage and accuracy

`--kv-dtype q8_0` stores a binary16 scale and 32 signed bytes per block
of each head. Partial final blocks have zero padding. The page allocator,
speculative undo log and prefix serializer copy the original block bytes.
The scalar and RVV 1.0 attention kernels dequantize directly into the key dot
product and value accumulation. The loader checks a capability symbol on
each attention or predictor DSO before it hands the DSO a Q8_0 page.
The current runner also loaded the actual `bd1e472` attention and predictor
kernels in f32 and f16 and emitted the same five IDs in both cases. A Q8_0
request rejected those kernels at the capability check before inference.

- With two 256-wide heads, one 256-token K+V page occupied 278,528 bytes
  in q8_0, 524,288 in f16 and 1,048,576 in f32. That saves 46.875% and
  73.4375% of the respective page payloads. Whole-process memory includes
  GDN state, score directories, weights and scratch.
- A 99-element fixture with differing block scales, zeros and a partial tail
  gave cosine similarity 0.999996. Across three 288-row attention sequences
  the minimum hidden/logit cosine was 0.9999997065. All 90 greedy selections
  and all 774 intermediate prefill argmaxes matched f32.
- The test crosses page 256, rewinds verifier transactions of different
  lengths, appends replacement rows, and round-trips snapshots under dense,
  Sink and H2O policies. A different dtype rejects the same snapshot.
- Two independent prompts through the generated mixed W4 model on two MPI
  ranks matched all 95 free-running Q8_0 and f32 greedy IDs. A depth-three
  MTP run with H2O and all four OS/TCM flags matched all 22 reference IDs.

## Tier-2 checkpoint contract

`--prefix-cache-dir DIR` enables both tiers. `--prefix-cache-disk-mb N`
sets one budget per directory, defaulting to 1,024 MiB. A rank writes its
committed snapshot as `DIR/<sha256-key>.bpkv`. The version-1 header records
endianness, committed position, lengths, plan identity and a SHA-256 digest.
The plan binds the bundle, ordered rank ranges, wire and transport, KV dtype,
context and eviction settings, prefill mode and predictor configuration.
The file key also binds the rank, its local shape and the exact token IDs.

Publication uses a same-directory temporary file, fdatasync, rename and
directory fsync. Advisory locking coordinates processes sharing the directory.
A RAM miss scans candidate headers and token keys, then preads and checks
the selected payload. Every rank must restore successfully before rank zero
reports a hit. Restoration gives the slot private state and retains an
independent RAM checkpoint. RAM and disk hits refresh disk LRU. Checkpoints
still need to fit the existing per-entry RAM admission budget. Disk writes
are synchronous and cold candidate lookup scans the directory.

- On a fresh two-rank process, each of f32, f16 and q8_0 restored 64 rows and
  reproduced three output IDs and all 2,976,840 logit bytes per dtype.
  Removing all disk files afterward still yielded a 64-row RAM hit.
- Truncating or flipping a payload byte in either rank's Q8_0 shard, or
  installing an f16 header under a Q8_0 filename, produced a zero-token hit
  and byte-identical recomputation.
- With MTP, matching the shifted 65th token restored 64 rows. Divergence at
  token 65 forced a cold prefill. Concurrent writers stayed within an exact
  1,024-byte test budget, and touching the older entry changed the eviction victim.
- Through the HTTP gateway, a fresh two-rank Q8_0 engine with overlapped MTP
  restored 106 tokens and reproduced four output IDs. The test inspects the
  running ranks' argv to verify forwarding of the directory, disk budget,
  dtype and OS flags.

## Linux and TCM controls

- `--thp` requests `MADV_HUGEPAGE` and `MADV_WILLNEED` on each valid
  read-only weight mapping. The WSL kernel accepted both calls on the 2 MiB
  file fixture, preserved the contents, and rejected unaligned advice harmlessly.
  A 2 MiB page covers 512 base pages of 4 KiB. The test measures syscall
  acceptance and content parity.
- `--pin-cores` enumerates CPUs in the rank's allowed mask and chooses one
  representative of each visible package/core pair. Dedicated workers bind
  themselves with pthread affinity. The participating caller restores its
  original mask after each parallel region. Affinity is opt-in.
- `--spin-us N` polls a generation or completion counter for the requested
  interval before a private futex wait. The default is zero. Tests grow and
  resize active teams, stress repeated barriers and complete teardown with
  zero and 50 microseconds. They check worker affinity and the caller's mask.
- `--use-tcm` enables up to 64 KiB per leased GDN state tile. Allocations
  stay clear of the generated IME workspace and other live tiles. GDN copies
  the state back on release. Without an available tile, it uses the stage's
  existing 64-byte-aligned RAM. Native tests exercised absent, disabled, busy
  and oversized allocations, real production GDN calls against a mock
  region, bit-identical prefill/decode/state and release of every lease.
  Generated f32 components keep a one-thread default. Pin alone and spin
  alone each activated two workers on this host.
  The four runs using default, pin, spin and TCM fallback reproduced the
  same 744,960 f32 logits and three greedy IDs.

## Verification

**112/112 CTests passed in GCC Release and 112/112 passed under ASan,
UBSan and LeakSanitizer.** Each run included 35 Route B host/MPI tests, 62
pipeline tests, 12 server tests and 3 packing/codegen tests. The suites
covered all 106 K-Ultimate cases and six R2 additions. The Release and sanitizer
JUnit results have identical test names, zero skipped or disabled cases, and
zero failures. The sanitizer runs reported zero errors and zero leaks.

The host suite took 90.57 s in Release and 148.77 s with instrumentation.
The other 77 tests took 27.15 s and 31.12 s respectively.
Logs and JUnit results are in `build-r2/{release,san}-{host,top}.{log,xml}`.
`build-r2/acceptance-summary.json` records the audited counts.

GCC 13.3 built the Release and sanitizer hosts under Linux with a maximum of
two build jobs. The sanitizer configuration used
`-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer`
and `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`. Both configurations
use Linux MPICH 4.2.0. The sanitizer host uses the GCC sanitizer runtime,
including for the Clang-built generated W4 fixtures. Dependencies, fixture
outputs, scratch and logs were staged in `build-r2/` inside this worktree.

The deterministic mixed W4 fixture uses the Qwen3.8-27B tokenizer and chat
template at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.
All five tokenizer assets and the derived vocabulary match the existing
27B deployment manifest. An initial run with a synthetic tokenizer rendered
40 tokens for the DSpark regression and missed the two-token draft case.
With the original assets the input has 73 tokens and the default draft-width
histogram returns to 3, 1 and 32 for widths one, two and three. Both wire modes ran
the original test assertions and production confidence thresholds. The smaller TP
and focused integration fixtures retain their synthetic vocabularies.

To repeat the exact host gates in the prepared worktree, run from its root
with the Linux MPI, Python and fixture settings used by the build.

```sh
source build-r2/env
for mode in release san; do
  cmake --build "build-r2/host-$mode" -j 2
  ctest --test-dir "build-r2/host-$mode" -j 2 --output-on-failure
  ctest --test-dir "build-r2/top-$mode" -j 2 --output-on-failure
done
```

For a fresh host configuration, set `BJ47_SPEC_TEST_BUNDLE` to the mixed
W4 manifest, `BJ47_FP32_TEST_BUNDLE` to the generated f32 manifest,
`ROUTE_B_TP_SOURCE` to the TP source manifest and `ROUTE_B_TP_BUNDLE` to
its sharded directory. The full local gate uses all four inputs.

### RISC-V cross-check

The MPI runner and serving executable linked with the Linux RV64 GCC
toolchain and target OpenSSL/MPICH. Clang cross-compiled generated f32 and
W4 DSOs for `rv64gcv_zfh_zvfh`. A second Q8 kernel build used `rv64gcv`.
Both ISA configurations passed precision, Q8_0, page, Sink and H2O tests
under local QEMU with VLEN 1024. QEMU ran the small f32 and W4 models with
Q8_0 and all four OS/TCM flags, returning IDs `[103, 100, 101]` on both.

The production 27B W4+IME template build linked the component runtime and
all five DSOs. QEMU loaded their descriptors with width 5,120 and context
4,096. The attention and predictor objects contain INT8 widening
(`vsext.vf4`), narrowing conversion and ordered reductions. The GDN DSO
imports both TCM lease symbols. All 134 weight entries, representing
31,208,607,872 bytes, match the tracked production manifest. The generated 27B manifest ID is
`52c5fd26b5db64a04e0818fe26fa13071b038a198c721c9a5dd364031e075103`.
This gate verifies receipts and compiled descriptors. Numerical execution
used the two small generated models. Local receipts include
`build-r2/cross/rvv-base.log`, `rvv-qemu.log`, `f32-guest.log`,
`w4g32-guest.log` and `27b-qemu.log` under that directory.

## Integration with Track R1

The three-way comparison used R1 `48b1a0f` and base `bd1e472`.
Twelve files overlapped. The per-file three-way comparison found nine
conflicting hunks in four files. The other eight merged textually.

1. In `ResidentGenerate.h`, preserve R1's sliced prefill and report the
   collectively restored token count on the initial admission. A resumed
   slice keeps its cursor and must emit exactly one acceptance per request.
2. In `MtpGenerate.h`, emit deferred acceptance after the initial restore,
   retain predictor lookahead and leave resume commands on their existing path.
3. In `HybridKernel.cpp`, acquire the GDN tile for the correct slot and head.
   Preserve R1's row-to-slot mapping in the Q8_0 attention dispatcher. Export
   both the batched decode entry and the Q8_0 capability symbol.
4. In `server.py`, forward both sets of runner flags. Include any merged
   scheduling option that changes checkpoint arithmetic in the persistent
   fingerprint. Run a two-rank cold restart with `--decode-batch 4`,
   `--prefill-chunk 256`, Q8_0 and H2O, including a damaged downstream shard.

The R1 comparison used Git objects only. This branch contains R2 changes.

## Changed files

```text
models/deepseek_r1/pipeline/DiskPrefixCache.cpp
models/deepseek_r1/pipeline/DiskPrefixCache.h
models/deepseek_r1/pipeline/DistributedGenerate.h
models/deepseek_r1/pipeline/ResidentGenerate.h
models/deepseek_r1/pipeline/ResidentPrefix.h
models/deepseek_r1/pipeline/RouteBMain.cpp
models/deepseek_r1/pipeline/TemplateBundle.cpp
models/deepseek_r1/pipeline/TemplateBundle.h
models/deepseek_r1/pipeline/TemplateStage.cpp
models/deepseek_r1/pipeline/route_b/HybridKernel.cpp
models/deepseek_r1/pipeline/route_b/MtpGenerate.h
models/deepseek_r1/pipeline/route_b/PagedKV.h
models/deepseek_r1/pipeline/route_b/Q8KV.h
models/deepseek_r1/pipeline/route_b/README.md
models/deepseek_r1/pipeline/route_b/Runtime.c
models/deepseek_r1/pipeline/route_b/host/CMakeLists.txt
reports/pp-k3-real/track_r2_q8_nvme_os_report.md
runtime/include/buddy/runtime/pipeline/PrefixCache.h
runtime/include/buddy/runtime/pipeline/RouteB.h
runtime/spacemit/BuddySpacemitTcm.c
runtime/threadpool/BuddyThreadPool.c
tests/Pipeline/RouteBKVEngine.cpp
tests/Pipeline/RouteBNvmeBudget.cpp
tests/Pipeline/RouteBOsAndTcm.cpp
tests/Pipeline/RouteBPrefixCache.cpp
tests/Pipeline/test_route_b_fp32_runtime.py
tests/Pipeline/test_route_b_nvme_prefix_cache.py
tests/Pipeline/test_route_b_r2_gateway.py
tools/buddy-codegen/build_route_b_hybrid.py
tools/buddy-codegen/prepare_route_b_tp.py
tools/route_b_serve/server.py
```
