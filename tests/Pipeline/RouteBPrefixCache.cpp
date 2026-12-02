// SPDX-License-Identifier: Apache-2.0
#include "buddy/runtime/pipeline/PrefixCache.h"
#include "route_b/PagedKV.h"

#include <limits>
#include <memory>
#include <stdexcept>

using Cache = PrefixCache<std::unique_ptr<int>>;
using Tokens = Cache::Tokens;

static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

static void save(Cache &cache, uint64_t id, const Tokens &key,
                 size_t bytes = sizeof(int)) {
  require(cache.prepare(id, key, bytes), "reservation failed");
  cache.insert(id, key, bytes, std::make_unique<int>(static_cast<int>(id)));
}

static void checkKvIdentity() {
  using namespace buddy::runtime::pipeline;
  const KvOptions active{KvDtype::F16, KvEvict::H2O, 257, 3};
  Cache cache(8, 4096, true, active.identity(512));
  save(cache, 1, {17, 42});
  const Tokens query{17, 42, 9};
  require(cache.find(query, active.identity(512)).id == 1,
          "identical KV configuration missed");
  for (const KvOptions &other :
       {KvOptions{KvDtype::Q8_0, KvEvict::H2O, 257, 3},
        KvOptions{KvDtype::F32, KvEvict::H2O, 257, 3},
        KvOptions{KvDtype::F16, KvEvict::Sink, 257, 3},
        KvOptions{KvDtype::F16, KvEvict::H2O, 256, 3},
        KvOptions{KvDtype::F16, KvEvict::H2O, 257, 2}}) {
    require(cache.find(query, other.identity(512)).id == 0,
            "incompatible KV configuration hit a resident checkpoint");
  }
  require(cache.find(query, active.identity(256)).id == 0,
          "incompatible logical context hit a resident checkpoint");
}

static void checkShiftedSingleRow() {
  Cache cache(4, 4096, true, "predictor", true);
  save(cache, 1, {17, 42});
  require(!cache.find({17}).id && !cache.find({17, 9}).id,
          "first predictor row reused without its shifted token");
  const auto exact = cache.find({17, 42});
  const auto longer = cache.find({17, 42, 9});
  require(exact.id == 1 && exact.length == 1 && longer.id == 1 &&
              longer.length == 1,
          "one-row predictor checkpoint was not restored");
}

static void checkAttention() {
  Cache cache(8, 4096, false);
  save(cache, 1, {5, 7, 1, 2});
  save(cache, 2, {5, 7, 9, 3});
  auto hit = cache.find({5, 7, 9, 8});
  require(hit.id == 2 && hit.length == 3, "deepest diverging branch");
  hit = cache.find({5, 7, 1, 2});
  require(hit.id == 1 && hit.length == 3, "replay final prompt token");
  hit = cache.find({5, 7, 1, 2, 8});
  require(hit.id == 1 && hit.length == 4, "complete cached prefix");
  require(cache.find({5, 7}).length == 1, "prompt shorter than snapshot");
  require(cache.find({5}).id == 0 && cache.find({}).id == 0,
          "empty or single-token prompt");
  require(cache.find({2, 5}).id == 0, "first token diverges");
}

static void checkRecurrent() {
  Cache cache(8, 4096, true);
  save(cache, 1, {6, 1});
  save(cache, 2, {6, 1, 4, 0});
  save(cache, 3, {6, 1, 4, 0, 8, 8});
  require(cache.find({6, 1, 4, 0, 8, 8, 1}).id == 3,
          "deepest recurrent boundary");
  auto hit = cache.find({6, 1, 4, 0, 8, 8});
  require(hit.id == 2 && hit.length == 4, "exact hit uses prior boundary");
  hit = cache.find({6, 1, 4, 0, 8, 9});
  require(hit.id == 2 && hit.length == 4, "divergence uses prior boundary");
  require(cache.find({6, 1, 4}).length == 2, "earlier prompt boundary");
  require(cache.find({6, 1}).length == 0, "first exact boundary must replay");
  require(cache.find({6, 2, 4}).length == 0, "no partial recurrent restore");
}

static void checkEviction() {
  Cache cache(2, 4096, false);
  save(cache, 1, {1});
  save(cache, 2, {2});
  require(cache.get(1) && **cache.get(1) == 1, "snapshot payload");
  save(cache, 3, {3});
  require(!cache.get(2) && cache.get(1), "lookup updates LRU");
  save(cache, 4, {1});
  require(!cache.get(1) && cache.size() == 2 && cache.get(3),
          "duplicate key replaces snapshot");
  save(cache, 4, {4});
  require(cache.find({1, 2}).id == 0 && cache.size() == 2, "reuse slot id");
  cache.erase(4);
  cache.erase(4);
  require(cache.size() == 1 && !cache.get(4), "idempotent erase");
}

static void checkBudget() {
  Cache cache(10, 2048, false);
  save(cache, 1, {1}, 800);
  save(cache, 2, {2}, 800);
  require(cache.get(1) != nullptr, "two snapshots fit");
  save(cache, 3, {3}, 800);
  require(cache.size() == 2 && !cache.get(2), "byte eviction");
  require(cache.canFit(1, 1400) &&
              !cache.canFit(size_t(std::numeric_limits<int>::max()) + 1, 0) &&
              !cache.canFit(std::numeric_limits<size_t>::max(), 0),
          "preflight rejects oversized keys before allocating or broadcasting");
  require(!cache.prepare(1, {1}, std::numeric_limits<size_t>::max()),
          "oversized charge overflow");
  require(!cache.prepare(5, Tokens(256, 1), 0), "token bytes count in budget");
  require(cache.size() == 2 && cache.get(1) && cache.bytes() <= 2048,
          "reject oversized snapshot without disturbing existing entries");
  require(cache.prepare(4, {4}, 1400), "reserve before allocation");
  require(cache.size() == 0 && cache.bytes() <= 2048, "pre-evict all victims");
  require(!cache.get(4) && !cache.find({4, 9}).id, "unpublished reservation");
  cache.erase(4);
  require(cache.bytes() < 1400, "release cancelled reservation");
  Cache empty(0, 4096, false), tiny(10, 0, false);
  require(!empty.prepare(1, {1}, 0) && !tiny.prepare(1, {1}, 0),
          "disabled cache");
}

// Exhaustively compare radix lookup against a linear reference. The minimum
// token exercises ordering of a terminal immediately before an outgoing edge.
static void checkReference(bool hybrid) {
  const int64_t first = std::numeric_limits<int64_t>::min();
  const std::vector<Tokens> keys{{first},          {first, 2},
                                 {first, 2, 3, 2}, {first, 2, first, 3},
                                 {2, 3},           {3, 2, 2, 3}};
  Cache cache(keys.size(), 4096, hybrid);
  for (size_t i = 0; i < keys.size(); ++i)
    save(cache, i + 1, keys[i]);
  const std::vector<int64_t> alphabet{first, 2, 3};
  for (int code = 0; code < 243; ++code) {
    Tokens prompt;
    int digits = code;
    for (int depth = 0; depth < 5; ++depth) {
      prompt.push_back(alphabet[digits % 3]);
      digits /= 3;
      size_t best = 0;
      for (const auto &key : keys) {
        size_t n = 0;
        while (n < key.size() && n + 1 < prompt.size() && key[n] == prompt[n])
          ++n;
        if (!hybrid || n == key.size())
          best = std::max(best, n);
      }
      const auto hit = cache.find(prompt);
      require(hit.length == best, "radix lookup disagrees with reference LCP");
      if (best) {
        const auto &key = keys.at(hit.id - 1);
        require(
            best <= key.size() && (!hybrid || best == key.size()) &&
                std::equal(prompt.begin(), prompt.begin() + best, key.begin()),
            "selected snapshot has different tokens");
      }
    }
  }
}

int main() {
  checkKvIdentity();
  checkShiftedSingleRow();
  checkAttention();
  checkRecurrent();
  checkEviction();
  checkBudget();
  checkReference(false);
  checkReference(true);
}
