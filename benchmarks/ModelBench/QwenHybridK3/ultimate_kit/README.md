# Unified 27B board kit

Run these commands after the second board is back online and the existing gateway has been drained. Stage the tarball and its SHA-256 sidecar at the same absolute path on each board. Set `RELEASE` on each board to the installed complete 27B PP release. The separate bundle directory must be on the same filesystem as its weights. Rank 1 also needs the embedding table.

On **each board**, from the directory containing the archive and sidecar, run

```sh
sha256sum -c track-kv-ultimate-board-kit.tar.gz.sha256
tar -xzf track-kv-ultimate-board-kit.tar.gz
KIT=$(realpath track-kv-ultimate-board-kit)
(cd "$KIT" && sha256sum -c SHA256SUMS)
BUNDLE="$(dirname "$(realpath "$RELEASE")")/bundle-kv-ultimate"
python3 "$KIT/prepare.py" "$RELEASE" "$BUNDLE"
```

Preparation hashes every weight and tokenizer asset before hard-linking it into the separate bundle. The kit supplies the linked runner, runtime, five DSOs, unified manifest and gateway module. Both boards must use identical absolute paths for `KIT`, `RELEASE` and `BUNDLE`. The original release provides the launcher, rank list, Python tokenizer dependencies and vector-length probe.

On the **launch board**, run

```sh
"$KIT/run-benchmarks" "$RELEASE" "$BUNDLE" "$KIT/results-$(date +%s)"
```

The first matrix tests 1K, 4K and 8K exact prompts with dense f32, dense f16, f16 Sink and f16 H2O. The second compares one-slot synchronous, two-slot alternating and two-slot overlap for each paged f16 policy. The overlap case enables native prefix checkpoints, requires a hit on each measured request and verifies all generated IDs against its one-slot reference. Per-case JSON records timings, memory and IDs. Restore the original gateway using its normal service startup after benchmarking.
