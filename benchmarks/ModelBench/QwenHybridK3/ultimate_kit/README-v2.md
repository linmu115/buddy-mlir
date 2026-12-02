# Unified 27B board kit v2

After both boards recover, drain the gateway and stage the tarball and checksum at the same absolute path on each board. Set `RELEASE` to the installed M1-compatible 27B PP release with all weights, tokenizer assets and Python dependencies. Use a new bundle directory on the same filesystem as the weights. Run on both boards:

```sh
sha256sum -c track-ultimate-v2-board-kit.tar.gz.sha256
tar -xzf track-ultimate-v2-board-kit.tar.gz
export KIT=$(realpath track-ultimate-v2-board-kit)
(cd "$KIT" && sha256sum --strict --quiet -c SHA256SUMS)
export BUNDLE="$(dirname "$(realpath "$RELEASE")")/bundle-ultimate-v2"
python3 "$KIT/prepare.py" "$RELEASE" "$BUNDLE"
```

Preparation verifies the size and SHA-256 of all 134 weight entries and the tokenizer digests, then hard-links those files and installs the runner, component runtime, five template DSOs and gateway. Both ranks use the same absolute paths and the MPICH installation recorded in `$RELEASE/mpiexec.path`. The launch board reads the comma-separated rank pair in `$RELEASE/k3-hosts`. Each board supplies its original `vlen` probe.

Set `CACHE` to the **same new absolute path on local NVMe on each board**, with at least 4 GiB free per rank. On each board run `test ! -e "$CACHE"` and check the backing device with `findmnt -T "$(dirname "$CACHE")"`. On the launch board run:

```sh
export PATH="$(dirname "$(cat "$RELEASE/mpiexec.path")"):$PATH"
export PYTHONDONTWRITEBYTECODE=1
python3 "$KIT/bench_v2.py" "$KIT" "$RELEASE" "$BUNDLE" "$CACHE" "v2-results-$(date +%s)"
```

The benchmark launches three fresh two-rank engines. The first records sequential monolithic Q8_0 greedy IDs. The second submits two concurrent requests with decode width 2, prefill quantum 256, native prefix checkpoints, THP, core pinning, 50 µs spin and TCM. The third repeats the same workload against the populated NVMe directory. The driver checks exact IDs, initial misses, restart hits and distinct live slots. Each JSON records time to first token, token timestamps, decode-window duration and count, restored rows and post-run per-rank RSS and swap. Divide the decode token count by the window in seconds for aggregate tokens/s. Inspect both ranks for zero swap. Use a fresh cache and output directory for each independent repetition, then resume the gateway with its existing service command.
