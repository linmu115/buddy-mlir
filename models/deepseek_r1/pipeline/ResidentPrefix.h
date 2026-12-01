// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "DistributedGenerate.h"
#include "buddy/runtime/pipeline/PrefixCache.h"

namespace buddy::runtime::pipeline::detail {

// Every control operation starts at rank zero. The PrefillStart/CheckpointTurn
// header wakes the downstream ranks before they enter the collectives below.
class ResidentPrefix {
  using Cache = PrefixCache<StagePrefixSnapshot>;
  Cache cache;
  Stage &stage;
  MPI_Comm comm;
  int rank;
  uint64_t nextId = 0;

public:
  using Tokens = std::vector<int64_t>;
  using Match = Cache::Match;
  ResidentPrefix(const DistributedGenerateOptions &opts, Stage &stage,
                 MPI_Comm comm, int rank)
      : cache(opts.prefixCacheEntries, opts.prefixCacheBytes,
              opts.hybridPrefixCache),
        stage(stage), comm(comm), rank(rank) {}

  Match find(const Tokens &tokens) const { return cache.find(tokens); }

  int restore(int slot, int promptLength, Match match, int &systemEnd) {
    uint64_t decision[] = {match.id, match.length, uint64_t(systemEnd)};
    mpiCheck(MPI_Bcast(decision, 3, MPI_UINT64_T, 0, comm));
    if (decision[1] >= uint64_t(promptLength) ||
        decision[2] > uint64_t(promptLength) ||
        bool(decision[0]) != bool(decision[1]))
      throw std::logic_error("invalid prefix cache decision");
    systemEnd = int(decision[2]);
    stage.setActiveSlot(slot);
    if (decision[0]) {
      const auto *snapshot = cache.get(decision[0]);
      if (!snapshot)
        throw std::logic_error("missing distributed prefix snapshot");
      stage.restorePrefix(slot, *snapshot, int(decision[1]));
    } else {
      stage.clearSlot(slot);
    }
    return int(decision[1]);
  }

  // A union of rank-local LRU decisions would leave un-restorable IDs.
  // Charge the largest partition to every cache. Evict before allocating the
  // payload and publish only if every rank successfully captured its state.
  template <typename Advance>
  void save(int slot, int position, const Tokens &rootTokens, Advance advance) {
    uint64_t cost = stage.prefixSnapshotBytes(position);
    mpiCheck(
        MPI_Allreduce(MPI_IN_PLACE, &cost, 1, MPI_UINT64_T, MPI_MAX, comm));
    Tokens key(position);
    if (!rank)
      std::copy_n(rootTokens.begin(), position, key.begin());
    mpiCheck(MPI_Bcast(key.data(), position, MPI_INT64_T, 0, comm));
    const auto id = ++nextId;
    if (!cache.prepare(id, key, cost))
      return;
    advance();
    StagePrefixSnapshot state;
    int captured = 1;
    try {
      state = stage.savePrefix(slot, position);
    } catch (const std::bad_alloc &) {
      captured = 0;
    }
    mpiCheck(MPI_Allreduce(MPI_IN_PLACE, &captured, 1, MPI_INT, MPI_MIN, comm));
    if (captured)
      cache.insert(id, key, cost, std::move(state));
    else
      cache.erase(id);
  }
};

// The same one-row kernel advances both prompt and assistant history. In
// particular a chunk-GDN solve and serial recurrence round differently.
template <typename WireElement>
const void *residentPrefixRow(Stage &stage, BatchLink<WireElement> &link,
                              int slot, int pos, int rank, int last, int slots,
                              int64_t token, bool logits) {
  void *input = &token;
  if (rank) {
    auto frame = link.receiveActivation(slots);
    if (frame.kind != BatchActKind::PrefillChunk || frame.slot != slot ||
        frame.pos != pos || frame.rows != 1)
      throw std::runtime_error("unexpected prefix cache activation");
    input = link.activationData();
  }
  const auto *out = stage.prefixRow(input, pos, logits);
  if (rank != last)
    link.sendActivation(slot, pos, out, 1, BatchActKind::PrefillChunk);
  return out;
}

template <typename WireElement>
void checkpointTurn(ResidentPrefix &prefix, Stage &stage,
                    BatchLink<WireElement> &link, int slot, int position,
                    bool consumeLast, const ResidentPrefix::Tokens &tokens,
                    int rank, int last, int slots) {
  link.sendControl(BatchActKind::CheckpointTurn, slot, position, 0,
                   consumeLast);
  prefix.save(slot, position, tokens, [&] {
    if (consumeLast) {
      stage.setActiveSlot(slot);
      residentPrefixRow(stage, link, slot, position - 1, rank, last, slots,
                        rank ? 0 : tokens.back(), false);
    }
  });
}

} // namespace buddy::runtime::pipeline::detail
