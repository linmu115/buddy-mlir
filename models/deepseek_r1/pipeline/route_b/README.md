# Qwen2 and Qwen3-MoE K3 component kernels

Export from the original full-model configuration. Use the same native Buddy
Python packages, MLIR binaries and K3 cross toolchain as a working Route A build.

```sh
python3 tools/buddy-codegen/import_pipeline_stage.py --config "$CONFIG" \
  --route-b --load-mode lazy --output-dir "$BUNDLE"
cmake -G Ninja -S models/deepseek_r1/pipeline/route_b -B "$BUILD" \
  -DCMAKE_C_COMPILER="$RISCV_CC" -DCMAKE_CXX_COMPILER="$RISCV_CXX" \
  -DBJ47_ROUTE_B_BUNDLE="$BUNDLE" -DBJ47_BUDDY_OPT="$BUDDY_OPT" \
  -DBJ47_LLVM_TOOLS="$LLVM_BIN" -DBJ47_CRUNNER="$RISCV_CRUNNER"
cmake --build "$BUILD" --target bj47-route-b-kernels
```

The export directory must be new. Publication occurs after every layer graph and weight layout has been checked. Only the
first decoder goes through fusion and MLIR emission. `components.json` indexes
content hashes and global layer IDs. `slots.json` uses layer 0 names as
template-local names. For another global layer, substitute its index in the
source keys. RoPE has its own file and independent offset space. Use the
ordered slots filtered by bucket when mapping weights.

Read the info descriptor on each DSO's own local handle. The decoder uses
caller-owned contiguous K, V, output and prepared cos/sin. Prepare once per
position per rank. Use distinct aligned input and output buffers. The arena
and worker pool are shared across the three libraries. Place
`libbj47_kernel_runtime.so` next to the kernels. Entries serialize scratch
arena use and the host retains ownership of results across calls.

The head reports kernel ABI 2 using the V1 info structure. Call
`lm_head_prefill` on the final hidden row of a chunk and `lm_head_decode` on
a decoded row. `lm_head` aliases decode. Route A normalizes before selecting
the chunk's last row and fuses decode normalization into the quantized
projection. These paths have different reduction orders.

Each `*.kernel.json` identifies a linked artifact and its exports. The build
directory contains the generated C++ signatures, MLIR before and after copy
elimination, LLVM IR and RISC-V objects. The runtime can construct
`TemplateStage` from these contracts in the next phase.

## Verification

```sh
python3 tests/Pipeline/test_route_b_counts_and_roles.py
python3 tests/Pipeline/test_route_b_pack_layout.py --self-test
python3 tests/Pipeline/test_route_b_pack_layout.py "$BUNDLE" \
  "$A/0-14" "$A/14-28" --receipt "$BUILD/slices.json"
"$RISCV_CC" -O2 -Iruntime/include tests/Pipeline/route_b_k3_harness.c \
  -lm -ldl -o "$BUILD/route-b-harness"
```

For the board fixture, supply the bundle and three Route A reference
directories. The first two contain the normal 0:14 and 14:28 `stage.so`
and both constant files. The last contains the normal 7:8 export's FP32
bucket and a `ref.so` exposing its two MLIR ciface entries and arena reset.
The harness uses layer 7's component Q4 file for this probe. Compare it
against the 7:8 Q4 export with `cmp` during fixture preparation.
Set the K3 runtime library path, select the AI core in the same shell and
exec the harness with these four arguments. It compares intermediate
hidden, logits and complete KV slots and verifies untouched cache spans.

The optional target `bj47_checked_heap_runtime` builds a verification backend in
`$BUILD/checked-heap`. Put that directory first in `LD_LIBRARY_PATH` and rerun
the same executable and component DSOs. It allocates scratch from the system
heap, rejects invalid frees, and clears and frees outstanding scratch on return.
The loaded runtime path is printed by the harness.

## Publish and run the MPI host

Place the matching tokenizer vocabulary alongside the stage-1 component
files. Publishing checks every weight and kernel against its receipt and
binds their hashes, tokenizer, runtime and model settings into the bundle ID.

```sh
python3 tools/buddy-codegen/gen_manifest.py --format route-b-json \
  --config "$BUNDLE/components.json" -o "$BUNDLE/route-b.json"
cmake -S models/deepseek_r1/pipeline/route_b/host -B "$HOST_BUILD" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$HOST_BUILD" --target buddy-pp-route-b
```

The host requires a C++17 compiler, MPI, nlohmann-json and OpenSSL Crypto.
Use the K3 toolchain and target OpenSSL libraries for a cross build. Set
`RISCV_MPI_DIR` to the target MPICH prefix. A kernel build can also enable
`BJ47_ROUTE_B_HOST` to expose the executable target in the same build tree.
Native host builds with testing enabled include mock-kernel and wire-protocol tests.
Build the default target before running `ctest --test-dir "$HOST_BUILD"`.

Deploy the index, vocabulary, kernels, shared runtime and weights to the
same relative paths on all participating hosts. Verify deployed file hashes
against the published index. Launch with the board's MPI fabric settings,
runtime library paths and AI-core selection. The host validates the index,
range chain and live kernel descriptors before generation. Each process
opens only the weight blobs belonging to its current range plus RoPE.

```sh
mpiexec -n 2 buddy-pp-route-b --bundle "$BUNDLE/route-b.json" \
  --ranges 0:14,14:28 --prompt "What is the capital of France?" --total-tokens 128
```

The runtime defaults to `--wire f32 --transport blocking`. Select
`--wire f16` to round hidden activations to binary16 during MPI transfer.
Each receiver expands them to f32 before running the next layer. Generated
tokens may change. All ranks must agree on both flags. With
`--transport async`, MPI sends own their buffers. On two ranks, set
`BUDDY_PP_COMPLETE_PREFILL_SEND=1` to complete each multi-row send before
the next chunk when using software MPI progress.

For a new request, restart with `--ranges 0:16,16:28`. Each process starts
with empty persistent KV for its new range. In MPMD jobs supply a single
`--stage-range A:B` per rank. A single rank defaults to the whole model.
`--total-tokens` follows the Route A total sequence length convention.
The baseline uses blocking FP32 transport and greedy sampling. Set
`BUDDY_PP_TIMING=1` for existing per-frame compute/communication intervals
and per-stage logical mapping/KV byte counts. Set `BUDDY_PP_OBSERVE=1`
to also emit READY, actual prompt IDs, rank-0 first-frame-to-token time and
per-rank Linux VmHWM for either route. READY precedes tokenization.

### Multi-stream decode

Repeat `--prompt` to run two to eight independent requests in one MPI job.
Every rank must use the same prompt count, ranges, wire precision and
transport. Rank 0 tokenizes the prompts and resolves `--total-tokens`
against each prompt length separately.

```sh
mpiexec -n 2 buddy-pp-route-b --bundle "$BUNDLE/route-b.json" \
  --ranges 0:16,16:28 --wire f16 --total-tokens 128 \
  --prompt "Explain why ice floats." --prompt "Explain why the sky looks blue."
```

Prefill runs in prompt order and initializes a separate, zeroed KV slot for
each request. All slots share the loaded templates, mapped weights and
operator scratch storage. Decode uses one nonblocking activation message per
stage hop and one nonblocking sample reply from the last rank to rank 0.
A slot gets its next step after its own reply. EOS and the token limit retire
each slot independently. In multi-stream mode `--transport` selects the
Prefill transport. Decode uses the same nonblocking protocol in either case.

Rank 0 writes one JSON object with aggregate Decode wall time, token count,
and throughput, plus each stream's prompt length, token IDs, TTFT and Decode
rate. Decode counts exclude the first token produced by Prefill. TTFT starts
at each stream's first Prefill frame. Per-stream Decode rate spans batch
Decode start through that stream's last reply. Set `BUDDY_PP_STORAGE=1` to
emit mapped weight and total KV byte counts without per-frame logging.
`BUDDY_PP_OBSERVE=1` reports each rank's Linux VmHWM.

Kernel files are small enough to check their complete SHA-256 before
dlopen on every launch. To recheck the contents of every local weight
mapping, add `--verify-weights`. This touches all its pages and is excluded
from hot-restart and residency measurements.

### Resident MPI and HTTP serving

Build the host target against the existing bundle. Each rank loads its
assigned templates and weights once. Rank 0 checks the vocabulary digest
when present and keeps the tokenizer vocabulary loaded between requests. Each
rank checks its loaded template DSOs and the bundle
runtime digest when present.

```sh
cmake --build "$HOST_BUILD" --target buddy-pp-route-b-serve
mpiexec -n 2 buddy-pp-route-b-serve --bundle "$BUNDLE/route-b.json" \
  --ranges 0:16,16:28 --wire f16 --serve --slots 2
```

Rank 0 reads JSONL on stdin. Wait for `ready`, then send one command per line.
The default is two KV slots, with one to eight supported. A submit with
`total_tokens` uses the same limit as the offline CLI. A submit with
`max_new_tokens` counts generated tokens, including the first prefill sample.
Omit the limit or pass zero to use the remaining context.

```jsonl
{"cmd":"submit","req_id":"a","prompt":"Why does ice float?","max_new_tokens":64}
{"cmd":"submit","req_id":"b","prompt":"为什么天空是蓝色的？","total_tokens":128}
{"cmd":"shutdown"}
```

Each request emits `accepted`, one or more `token` events, then `done`.
Invalid input emits `error`. Token step zero is the prefill sample. TTFT in
each token event starts at receipt of the complete command and includes queue
time. Engine event timestamps use the rank-0 monotonic clock. When a request
can be admitted, rank 0 drains already sent Decode frames before forwarding
PrefillStart. Each rank clears the selected KV slot before forwarding prompt
frames. Surviving requests resume Decode alongside the admitted request.
Shutdown and EOF finish the accepted and queued work, then close all ranks.

The standard-library gateway owns the MPI process and takes its launch
arguments directly. Build or install the host first, then use
`python3 tools/route_b_serve/server.py --help` for launcher flags. K3 mode
takes an absolute MPICH launcher, rank-ordered 1G `end0` addresses and the
board's VLEN probe. It selects the AI cores in each rank process and uses
TCP with NODELAY and eight compute threads. The gateway binds to loopback
by default. `GET /health` includes rank PIDs, VmRSS, VmHWM and VmSwap. It reads local
rank memory from `/proc` and uses the same SSH host addresses for other K3
ranks.

Use `GET /v1/models` to discover the served model and
`POST /v1/chat/completions` with the last user message, optional `max_tokens`
and `stream`. SSE deltas preserve UTF-8 across token boundaries. An
incomplete codepoint at the output limit is omitted. Set
`"route_b_metrics": true` to include a Route B event with each step, even
when the UTF-8 decoder is waiting for a complete character. For a streaming
terminal session, run `python3 tools/route_b_serve/stream_chat.py`.

### Scheduling greedy decode and long prompts

For a hybrid PP bundle, pass `--slots 4 --decode-batch 4 --prefill-chunk 256`
to the resident executable or the HTTP gateway. A single rank uses the
complete layer range. Two ranks use the same range split and activation wire
as ordinary serving.

- `--decode-batch 1|2|4` sets the maximum number of ready slots sharing a
  projection. With the default of 1, each slot takes its original scalar step.
  With 4, a queue of three ready slots uses a three-row kernel. One ready slot
  runs immediately on the scalar path. Batch rows carry independent KV, GDN
  and RoPE positions. Rebuild the hybrid template DSOs from this revision
  before enabling multi-row greedy decode on an existing weight pack.
- `--prefill-chunk 0|256|512` sets the number of prompt tokens per scheduler
  turn. The default of 0 finishes the prompt in one turn. The selected
  quantum must be a multiple of the bundle's native prefill width. Between
  slices the scheduler gives each active decoding slot a turn and emits its
  token replies. Prefix hits resume at the restored position. Canonical
  prefix checkpoints keep their row-by-row execution and native checkpoints
  keep the bundle's original frames.
- Chunked admission also works with speculative generation and two-rank
  `--mtp-overlap`. Multi-slot projection batching applies to ordinary greedy
  decode. Speculative verification uses the row dimension for the drafts of
  one slot.

Set `BUDDY_PP_TRACE_SCHEDULER=1` to include `decode_batch` (ordered slots
and positions) and `prefill_chunk` (request, slot and half-open prompt range)
in the engine JSONL stream. The ordering of these events and ordinary
`token` events shows when a decoding request advances during a long prefill.

### Prefix caching

Add `--prefix-cache` to the resident MPI command or HTTP gateway. Both
accept `--prefix-cache-max-mb 256` and `--prefix-cache-max-entries 8`
(the defaults). The byte limit is in MiB per rank. Every rank charges the
largest partition's checkpoint size so the same LRU entries fit on all
ranks. The limit covers cache payload, token keys and index bookkeeping.
Loaded weights, active generation slots and compute scratch have separate
memory costs. An oversized checkpoint is skipped before copying its state.

Pass `--prefix-cache-dir /path/to/cache` to enable persistent checkpoints.
This also enables the RAM cache. Each rank writes a versioned
`<sha256-key>.bpkv` file with an identity digest and a SHA-256 checksum over
the header fields, token IDs and exact state bytes. A restart reuses a
checkpoint after every rank validates its shard. Each slot receives private
state and the RAM LRU retains the restored checkpoint. Missing, damaged
or incompatible shards trigger a cold prefill. `--prefix-cache-disk-mb`
sets the budget per directory in MiB (default 1024). Shared directories
enforce one budget across all writers. A rank-local path on each machine
gives each rank its own budget. Checkpoint files contain token IDs and model
state. Choose a directory accessible only to the serving account.

Pure attention can restore an arbitrary common token prefix. A hybrid
checkpoint records the entire GDN state and the full-attention KV through a
specific position. The resident engine captures prompt and completed-turn
boundaries. With a structured Qwen chat request, an initial explicit
`system` message also gets a checkpoint when the tokenized ChatML markers
unambiguously identify its end. The deepest eligible checkpoint is chosen.
Both modes replay the final prompt token for sampling. On an exact hybrid
prompt match, replay starts at the previous eligible checkpoint.

The default cache mode uses the same one-row progression on cold and warm suffixes to
preserve the recurrence and KV bytes across request and turn boundaries.
Supply the entire conversation in `messages` on each HTTP call. BPE and
chat-template settings participate through their resulting token IDs.
With `route_b_metrics: true`, nonstreaming responses include
`route_b.ttft_us`, `route_b.token_ids` and `route_b.cached_tokens`. SSE
reports `cached_tokens` on the accepted event. A normal nonstreaming
response also exposes `usage.prompt_tokens_details.cached_tokens` when
caching is active. The feature is off by default.

A cache belongs to one pipeline and activation wire. Its identity includes
the model, prefill and speculation settings, KV dtype, eviction policy,
window, sink and logical context. For hybrid full attention and the predictor, snapshots preserve
the absolute next position, per-head retained rows and H2O scores, and
the original f32, f16 or q8_0 payload. Restoring allocates private KV pages for
the slot.

With `--mtp-overlap --slots 2`, each pending verify owns its slot's
rollback state on both ranks. For speculative serving, a key with N+1
token IDs restores N backbone and predictor rows because predictor row N-1
consumes the embedding of token N. The canonical cache also saves the
penultimate prompt row so an identical request can reuse it. A completed
turn becomes reusable after rank zero applies the verification reply and
all ranks capture the same committed boundary. Cacheable DSpark requests
advance the predictor on lookup hits to keep its checkpoint current.

For a 27B hybrid bundle, add `--prefix-cache-native-prefill` alongside
`--prefix-cache` to keep the original chunked prefill kernels and frame
alignment. The reusable position then ends on a complete native prefill
chunk. If turn one prefills 229 tokens and generates 32 assistant tokens,
a retained checkpoint at position 192 lets turn two skip 192 tokens. It
replays 37 tokens from the old prompt and the 32 assistant tokens if the
rendered history includes them. The partial prefill chunk contributes up to
63 tokens to replay. The previous turn's decode output is additional.
An exact prompt ending on a chunk boundary replays its full final chunk
to produce logits. LRU eviction can move the deepest available checkpoint
further back. Native prefill reproduces the uncached chunk arithmetic,
including the padded final frame. Use this mode to benchmark against the
original chunked cold path.

For an offline series, pass `--prefix-cache` and one or more `--prompt`
arguments to `buddy-pp-route-b`. Without speculation this runs the prompts in order on
one resident slot and emits the resident JSONL event stream. For
per-request TTFT measurements, submit a request after the previous
completion to exclude queueing.

## Qwen3.5 text hybrid bundles

The hybrid manifest carries one layer type per layer. The host binds the
corresponding `gdn_layer.so` or `full_attn_layer.so` at each local layer and
allocates the state sizes advertised by that template for each slot. Hybrid
templates extend the descriptor returned by `bj47_kernel_info_v1` and preserve
the six-argument layer entry points. `BJ47FrameRowsV2` supplies the logical row
count independently of the fixed wire capacity. Hybrid prefill appends each
prompt position once and uses the last valid row for the head.

Build a bundle from an indexed safetensors checkpoint and a line-indexed BPE
vocabulary (one token per ID). The f32 validation path accepts an f16 or f32
embedding table and uses f32 activations, projections and state. The exporter
reads only the text tensors required by the manifest. It retains lowered
MLIR, LLVM IR, the benchmark-independent build timings and the DSO hashes
under `--work`. Choose a new output directory for each build.

```sh
python3 tools/buddy-codegen/build_route_b_hybrid.py \
  --checkpoint "$CHECKPOINT" --vocab "$VOCAB" --model-id tiny-qwen3_8 \
  --embed-dtype f16 --output "$BUNDLE" --work "$WORK" \
  --buddy-opt "$BUDDY_OPT" --llvm-bin "$LLVM_BIN"
buddy-pp-route-b --bundle "$BUNDLE/route-b.json" --ranges 0:4 \
  --prompt 'Hello' --total-tokens 24
```

For K3, append the Clang target, sysroot, GCC toolchain and
`--cxx-flag=-march=rv64gcv_zfh_zvfh`. The f32 path uses RVV and an in-place,
per-token recurrence in prefill and decode. Projections, embedding lookup and
the GDN state update are destination-passing MLIR. The C++ template supplies
frame handling, convolution, normalization, attention and residual ordering.

The B1 scripts in `tests/Pipeline` generate the 4-layer fixture using the
locked checkpoint config and index, run the locked HF source as a CPU
oracle, and compare tensor traces from `RouteBHybridProbe.cpp`. The service
test switches all documented stage cuts against the same DSO hashes and
checks a staggered two-slot run with slot reuse. The hybrid tokenizer checks
the Qwen3.5 special token IDs and rejects an unencodable prompt.

### Native single-layer MTP

The hybrid exporter detects the 15 tensors of the one-layer predictor. Use
`--no-mtp` to export the backbone alone. Packed hybrid version 2 interleaves
gate and up RVV tiles and stores the two IME block ranges separately. Version
1 bundles still load with their original DSOs.

Pass `--mtp` to the CLI or resident server to enable greedy speculation.
Rank zero gathers shifted embeddings directly from its table in the stored
dtype. The last rank owns the predictor, its per-slot KV cache and the shared
head. It applies the backbone final norm before verification and feeds the
predictor's normalized output directly to the linear head. The first prompt
sample supplies the final shifted embedding.

A two-row verification saves GDN state after the current token. On rejection,
each rank restores that state and advances the slot by one position. The paged cache restores evicted rows and discards rejected appends. Acceptance advances the slot
by two positions. The service interleaves active slots at step boundaries and
emits a token event for each committed token. CLI results and resident done
events include proposal and acceptance counts, their ratio and generated
decode tokens per verification step. The first prefill token is excluded.

### Qwen3.8-27B on K3

The fixed 1024-bit VLEN head streams four weight banks per group for both
decode and two-row verification. Verification uses `lm_head_linear` with
`rows=2`. Both rows visit an 18 KiB weight window before advancing.
The packed layer templates fuse both residual additions into the projection
stores. With the original flat ABI and the 24-query/4-KV attention geometry, decode scores two queries
per group through visible length 384. Longer contexts split each KV head's
six queries into groups of four and two.

With `--prefill-ime`, the 64-row dense projections consume the existing
144-byte IME blocks using the original `smt.vmadot.hp` arithmetic. The
two-row 27B GLU uses the full-width RVV tile for each gate and up projection.
The weight offsets, pack version and exported kernel signatures are stable.
A binary upgrade also needs the matching template sizes, digests, runtime
digest and bundle ID in `route-b.json`.

GDN assigns each key head and its associated value heads to the same worker.
This workshare includes the paired f32 gate projections, depthwise convolution,
normalization and state update. The two-row entry snapshots each worker's state
slices immediately after the first row. Padded rows leave state untouched.
The A/B kernel retains the MLIR projection's eight K accumulators and rounds
products and additions separately.

The flat attention verifier schedules both rows in one workshare. Each row selects its own
group size and causal endpoint, including when it crosses visible length 384. Prefill appends valid
KV rows, assigns query heads to workers and scores only through each row's
position. Its tiled softmax recomputes an earlier prefix when the running
maximum rises. This preserves the ordered denominator and rounds probabilities
before the value product, including at the input boundary to the W4 mixer.
### Paged full-attention KV

Rebuild the runner and hybrid templates together using the hybrid exporter.
A slot starts with zero KV pages. Each full-attention layer and the optional
MTP predictor grow independently in 256-token pages. The 48 recurrent GDN
layers keep their original state layout. The CLI, resident runner and TP
runner accept the same options.

```sh
# Dense 16K context, with half-precision KV and the bundle's original weights
buddy-pp-route-b --bundle route-b.json --prompt "Hello" --total-tokens 128 \
  --kv-dtype f16 --kv-context 16384

# Four sink tokens, 510 heavy hitters and 510 recent tokens per KV head
buddy-pp-route-b --bundle route-b.json --serve --slots 1 \
  --kv-dtype f16 --kv-window 1024 --kv-sink 4 --kv-evict h2o
```

* `--kv-dtype f32|f16|q8_0` defaults to f32. Half precision rounds K after
  normalization and RoPE, and rounds V on insertion. Products, reductions and
  softmax use f32. At identical page counts f16 halves the KV payload. The
  activation wire dtype is selected separately with `--wire`.
* `q8_0` stores each 32 consecutive elements of a head as 32 signed bytes
  and one binary16 scale. A partial block is zero-padded. For head dimensions
  divisible by 32 the K/V page payload uses 26.5625% of f32 and 53.125% of
  f16. Attention widens values during the dot product and weighted sum.
  Regenerate the full-attention and predictor DSOs to use this dtype.
* `--kv-window W --kv-sink S` pins absolute positions `[0,S)`.
  With `--kv-evict sink` the other `W-S` entries hold the newest tokens.
  A positive window selects this policy by default. The sink defaults to zero.
* With `--kv-evict h2o`, each KV head keeps the accumulated normalized
  attention mass from its own query heads. Before admitting a row to a full
  window the layer evicts its lowest-scoring eligible middle token, breaking
  ties by oldest position. The new row attends to the pinned sinks, the
  best `floor((W-S)/2)` eligible middle entries and the remaining recent
  entries including itself. The implementation reuses the softmax weights
  from that scan and updates scores before the next row, including during
  chunked prefill. Require `0 <= S < W`.
* `--kv-evict none` is the default with no window. Dense mode keeps the
  manifest context by default. `--kv-context N` selects a logical limit
  in multiples of the prefill chunk. Windowed mode defaults to the largest
  supported chunk-aligned position in the signed 32-bit pipeline protocol.
  RoPE uses the absolute token position throughout. The KV memory bound
  applies to retained attention state. Prompt text, emitted token history
  and speculative lookup history have separate storage.
* New DSOs expose versioned paged entries and retain their flat-buffer entry
  points. The runner can serve a legacy bundle with its default, contiguous
  f32 cache. Opt-in paging features require updated attention templates and
  extended positions also require an updated GDN template. Regenerate the
  manifest's template receipts and bundle identity when relinking.

Verification runs a transaction on each affected layer. Prefix commit frees
empty tail pages and restores any rejected overwrites, directory entries and
scores. Tentative predictor rows are rewound before replay with committed
backbone hidden states. Clearing a slot releases its KV pages.

`BUDDY_KV_TIMING=1` records the per-rank attention scan time in nanoseconds,
physical KV page payload in bytes for the current backbone slot, and sampled
swap in KiB for every frame. `BUDDY_PP_OBSERVE=1` records peak process RSS
and terminal swap. The dual-rank quality and speed harness is documented in
[QwenHybridK3](../../../../benchmarks/ModelBench/QwenHybridK3/README.md).

### Linux memory and worker controls

The runner and HTTP gateway accept the same flags. `--thp` issues
`MADV_HUGEPAGE` and `MADV_WILLNEED` on mapped weight files. Linux chooses
the page size according to the filesystem, kernel configuration and memory
availability. `--pin-cores` binds the component pool to distinct physical
cores within the MPI rank's allowed CPU set when topology data is available.
`--spin-us N` sets how long a worker polls before a futex wait at dispatch,
completion and barriers. The default is zero microseconds.

With `--use-tcm`, a GDN head can borrow up to 64 KiB of CPU-local SpacemiT
TCM during prefill or decode. The kernel copies the updated state back at the
end of the head calculation. If the mapping is unavailable, busy or too small,
the kernel computes directly in its aligned host state. Use a freshly built
component runtime and GDN template to enable these controls.

### Multi-step greedy speculation

Use `--spec-mode dspark` for adaptive greedy verification (default depth 3,
`--dspark-tau 0.55 --dspark-min-p 0.35`). Use `--spec-mode mtp` for fixed
predictor depth or `--spec-mode ngram` for lookup without loading predictor
weights. All three accept `--max-draft 1|2|3`. The legacy `--mtp` keeps depth
one. Omitting speculative options runs the ordinary greedy baseline.

DSpark tries the most recent continuation of the longest matching suffix
(length 5 down to 3). Pure lookup also tries length 2 and uses scalar decode
on a miss. Each MTP step consumes the shifted embedding and normalized hidden
from the previous step. DSpark always retains its first proposal and drops a
deeper proposal when either the top probability or its running product falls
below the matching threshold. Lookup hits defer predictor KV updates until
MTP is needed again. Both the remaining token budget and context bound depth.

Verification sends exactly one to four hidden rows per stage hop; the reply
contains the accepted prefix length and one target token. GDN checkpoints
both convolution and recurrent state after each possible non-final prefix.
Attention clears rejected KV rows and advances by the committed prefix.
The alternating scheduler shares one checkpoint per layer across slots.
Compare greedy tokens within the same wire precision.

For two PP ranks, add `--mtp-overlap` to the CLI or HTTP gateway. For example,
`--serve --slots 2 --spec-mode mtp --max-draft 2 --mtp-overlap` selects two
concurrent requests at fixed depth two. The CLI also accepts repeated
`--prompt` arguments for a batch. The default for `--mtp-overlap` alone is
fixed depth one. A single slot uses the synchronous scheduler.

Rank zero can run the next slot's backbone while the last rank verifies the
previous slot and generates its draft. Each rank retains per-slot GDN
checkpoints until that slot commits. For MTP and DSpark the last rank needs
the bundle's original embedding table at the path in its manifest. It maps
the table read-only to gather shifted token rows locally.

Per-request JSON includes three-element arrays `draft_k_histogram`,
`mtp_k_histogram`, `draft_depth_proposed`, `draft_depth_accepted` and
`draft_depth_accept_rate` in order of increasing depth. Rates count
prefix-accepted tokens divided by all proposals at that depth.
`avg_drafted_k` and `avg_accepted_per_step` include lookup misses and scalar
tail steps in the step denominator.

To refresh an existing pack, pass its `route-b.json` as `--template-index` to
`build_route_b_hybrid.py` with the matching config, shape, dtype and IME
options. The fresh output directory contains the template DSOs, runtime (W4)
and updated index. The compiler checks the descriptor layouts and copies
weight receipts verbatim. Install the new index alongside the DSOs when both
ranks are offline. A deployment must keep the existing tokenizer and weights.

### Hybrid tensor parallelism

Pass `--tp-bundle DIRECTORY --wire f16` to the Route B executable under two
MPI ranks. The directory contains `tp.json` and a `rankN/route-b.json` for each
installed rank. Rank order follows the MPI launcher. Both stages process the
whole layer range. The endpoint rank owns embedding, logits, tokenizer and
optional MTP and DSpark. The verifier reduces two row-parallel projections
per layer. Each collective covers the valid rows times the hidden width.
Both ranks commit the same prefix and restore their local GDN and KV state.

The default TP transport is MPI. Select `--tp-transport tcp` for a
poll-based full-duplex socket or `--tp-transport tcp-spin` to spin on the
same socket and sleep briefly after 20 ms without progress. Both use
TCP_NODELAY and carry the commands, embedding frames and reductions on one
persistent connection. Rank 0 listens on an ephemeral port. Set
`--tp-tcp-iface IFNAME` on a two-host run so rank 1 can reach that port.
CLI values override `BUDDY_TP_TRANSPORT` and `BUDDY_TP_TCP_IFACE`. The interface falls back to
`MPIR_CVAR_NETWORK_IFACE`, then loopback. The wire precision applies to
reductions. The embedding frame stays in f32.

To time the production reduction hook locally, run
`mpiexec -n 2 ./tp_allreduce_bench --hops 128 --elems 2560 --iters 20 --iface lo`.
The benchmark times both ranks, checks the result bytes against MPI at the
same precision, and prints individual-hop and whole-batch statistics.

For direct resident generation, send JSONL to the endpoint stdin. Hydra
normally forwards stdin to rank 0. In that setup pass `--launcher-stdin`
to forward requests to the endpoint when it resides on rank 1. The relay
uses `MPI_THREAD_MULTIPLE`. The HTTP gateway enables it with
`server.py --tp-bundle DIRECTORY --spec-mode dspark --max-draft 3`.
A gateway on another node can read the original pack's vocabulary via
`--vocab-file`.

To reproduce the numerical integration test, use the exporter environment and
a release tokenizer directory. `PY`, `BUDDY` and `LLVM` select the Python
interpreter, buddy-opt and LLVM bin directory. Run from the repository root.

```bash
t="$PWD/build-tp-test"
mkdir -p "$t"
"$PY" tests/Pipeline/make_route_b_tp_fixture.py "$t/checkpoint"
"$PY" tools/buddy-codegen/build_route_b_hybrid.py \
  --checkpoint "$t/checkpoint" --output "$t/source" --work "$t/codegen" \
  --llvm-bin "$LLVM" --buddy-opt "$BUDDY" --embed-dtype f16 \
  --tokenizer-dir "$TOKENIZER" --variant w4g32 --threads 2 --context 128 --model-id tp-test
"$PY" tools/buddy-codegen/prepare_route_b_tp.py --config "$t/checkpoint/config.json" \
  --source "$t/source" --output "$t/plan" --llvm-bin "$LLVM" --buddy-opt "$BUDDY"
python3 tools/buddy-codegen/shard_route_b_tp.py --source "$t/source" --prepared "$t/plan" --output "$t/bundle"
cmake -G Ninja -S models/deepseek_r1/pipeline/route_b/host -B "$t/host" \
  -DCMAKE_BUILD_TYPE=Release -DROUTE_B_TP_SOURCE="$t/source/route-b.json" -DROUTE_B_TP_BUNDLE="$t/bundle"
ninja -C "$t/host" -j6
ctest --test-dir "$t/host" --output-on-failure
```

Use `--kv-heads 1 3` for an asymmetric build of this fixture, or `--host-rank 0`
to move the endpoint. The native test compares prefill, decode, 2–4 row
verification, MTP projections and free-running token IDs. It compares each
rank's complete cache bytes after every admissible verifier commit.
See the [27B Phase 1 report](../../../../reports/pp-k3-real/tp2_27b_phase1_report.md)
for the release byte budget, packed-weight workflow and silicon run commands.
