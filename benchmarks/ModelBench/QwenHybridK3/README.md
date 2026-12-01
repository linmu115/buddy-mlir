# Dual-rank Qwen hybrid benchmark

Place the launchers and Python scripts alongside the existing Route B bundle,
engine, gateway, tokenizer assets, Python dependencies in `pydeps/`, and VLEN
probe in `vlen`. Both ranks use the same release path. On the first rank,
`k3-hosts` holds the two comma-separated end0 addresses in rank order and
`mpiexec.path` holds the absolute path to the MPICH executable. The launcher
also accepts `K3_HOSTS` and `MPIEXEC` environment overrides.

Run `./start_27b_server.sh` for greedy decoding or add `--mtp`. The gateway
listens on loopback port 8081 by default. Run `./chat_27b.py --think` or
`./chat_27b.py --no-think` in another terminal. Both scripts accept `--port`.
The client accepts `/clear` and `/quit`. Stop the foreground server with Ctrl+C.

For the benchmark, expose the two entrypoints as symlinks in the first rank's
home directory and run `PYTHONPATH=pydeps python3 -u board-suite.py` there
from the release directory. It uses port 18082 for HTTP and writes case JSON,
stderr and per-rank memory samples under `exp16-resume/`. A restart reuses
completed case files for the same bundle and host configuration. For a fresh
measurement, archive that directory on both ranks before running the suite.

For the prefix-cache comparison, run `bench_prefix_cache.py` from the MPI
launch board with the resident service drained. Supply the existing
`--release`, the new rank wrapper as `--binary`, the updated gateway and BPE
modules with `--gateway-dir`, and a JSON path with `--output`. The wrapper
must resolve on both ranks. The driver replays the same three tokenized
turns through release P64, cache-mode cold, warm turn checkpoints and warm
native chunks. The JSON includes per-turn token IDs, TTFT, restored length
and per-rank memory samples. Use `--help` for budgets and repetitions.
## Long-context KV comparison

After the x86 release and ASan/UBSan gates pass, run `bench_kv.py` on the
first pipeline rank with matched rebuilt engine and template DSOs on both
ranks. Supply the configured two-rank launch command as an argument array.
For MPICH, explicitly export both observation flags to both ranks.

```bash
python3 bench_kv.py --bundle "$BUNDLE/route-b.json" \
  --corpus natural-corpus.txt --output "$RESULTS" --ranges 0:20,20:64 \
  -- "${MPI_LAUNCH[@]}"
```

`MPI_LAUNCH` ends at the runner and includes thread placement, library paths,
and `-env BUDDY_KV_TIMING 1 -env BUDDY_PP_OBSERVE 1`. Each fresh MPI job runs
one policy/context pair, preserving independent process peak RSS. The default
compares f32, f16, and f16 H2O at W=1024/S=4. Use `--include-sink` for an
additional sink-only row. Two repetitions reverse the policy order.

The reference corpus is Lewis Carroll's *Alice's Adventures in Wonderland*,
Project Gutenberg ebook 11, [GITenberg plain text](https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/master/11.txt).
The reference download has SHA-256
`0f9ea0b148d553177962a25edd2f56d36342c22576a3253a127b4fbeffa5687d`.
The harness starts at Chapter I, normalizes CRLF, uses the deployed
`qwen_bpe.py`, and checks the IDs echoed by the runner. All three prompts are
suffixes ending at token 8192, so their 32 held-out targets are identical.
PPL uses the raw next-token distribution and the true previous token. After
teacher forcing, generation emits 17 greedy outputs. The 16 inter-token
intervals align with the measured decode positions in each receipt. Attention
ms/token sums only the two pipeline stages' KV scans for those same intervals.

The output directory contains case inputs, stdout/stderr, decoded greedy
continuations and per-case JSON. Each receipt records corpus and bundle
hashes, both ranks' Linux VmHWM (KiB), final VmSwap, and the maximum VmSwap
observed at frame boundaries. A nonzero swap observation fails the case;
comparing the continuations and held-out PPL gives a paired quality check on
this passage.
