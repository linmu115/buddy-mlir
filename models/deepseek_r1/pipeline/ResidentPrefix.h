// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "DistributedGenerate.h"
#include "buddy/runtime/pipeline/PrefixCache.h"
#include <limits>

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
  const bool shiftedKey;

  bool allRanks(bool ready) const {
    int value = ready;
    mpiCheck(MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_INT, MPI_MIN, comm));
    return value != 0;
  }

public:
  using Tokens = std::vector<int64_t>;
  using Match = Cache::Match;
  ResidentPrefix(const DistributedGenerateOptions &opts, Stage &stage,
                 MPI_Comm comm, int rank, bool shiftedKey = false)
      : cache(opts.prefixCacheEntries, opts.prefixCacheBytes,
              opts.hybridPrefixCache, opts.prefixCacheIdentity, shiftedKey),
        stage(stage), comm(comm), rank(rank), shiftedKey(shiftedKey) {}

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
    // MTP predictor row N-1 also depends on token N.
    const size_t length = size_t(position) + shiftedKey;
    Tokens key;
    if (!cache.canFit(length, cost) || length > key.max_size())
      return;
    try {
      key.resize(length);
    } catch (const std::bad_alloc &) {
      // Peers must agree before entering the key broadcast.
    }
    if (!allRanks(key.size() == length))
      return;
    if (!rank)
      std::copy_n(rootTokens.begin(), length, key.begin());
    for (size_t offset = 0; offset < length;) {
      const int count = int(
          std::min<size_t>(length - offset, std::numeric_limits<int>::max()));
      mpiCheck(MPI_Bcast(key.data() + offset, count, MPI_INT64_T, 0, comm));
      offset += count;
    }
    const auto id = ++nextId;
    bool reserved = false;
    try {
      reserved = cache.prepare(id, key, cost);
    } catch (const std::bad_alloc &) {
      // prepare evicts the same victims on every rank before allocating its
      // node.
    }
    if (!allRanks(reserved)) {
      cache.erase(id);
      return;
    }
    advance();
    StagePrefixSnapshot state;
    bool captured = true;
    try {
      state = stage.savePrefix(slot, position);
    } catch (const std::bad_alloc &) {
      captured = false;
    }
    if (allRanks(captured))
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
