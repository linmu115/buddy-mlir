// SPDX-License-Identifier: Apache-2.0
#ifndef BUDDY_RUNTIME_PIPELINE_PREFIX_CACHE_H
#define BUDDY_RUNTIME_PIPELINE_PREFIX_CACHE_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <list>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Shared by RAM and disk lookups. A recurrent checkpoint represents one
// complete token key. MTP also keys the next ID used by its shifted embedding.
inline size_t restorablePrefixLength(size_t common, size_t stored, bool hybrid,
                                     bool shifted) {
  if (common <= size_t(shifted) || ((hybrid || shifted) && common != stored))
    return 0;
  return common - size_t(shifted);
}

// An in-process cache for one immutable stage/model configuration. In a
// distributed pipeline each rank supplies its local snapshot, but uses the
// same keys, IDs and byte charges (the largest rank's snapshot size).
template <class Snapshot> class PrefixCache {
public:
  using Tokens = std::vector<int64_t>;
  struct Match {
    uint64_t id = 0;
    size_t length = 0;
  };

  PrefixCache(size_t maxEntries, size_t maxBytes, bool hybrid,
              std::string identity = {}, bool shiftedKey = false)
      : limit_(maxBytes), hybrid_(hybrid), identity_(std::move(identity)),
        shiftedKey_(shiftedKey) {
    // Budget the small sorted index once. Every entry needs at least a
    // list node, an index pointer and one token, even on a weightless rank.
    const size_t minBytes = nodeBytes + sizeof(It) + sizeof(int64_t);
    capacity_ = std::min(maxEntries, maxBytes / minBytes);
    sorted_.reserve(capacity_);
    indexBytes_ = sorted_.capacity() * sizeof(It);
  }

  PrefixCache(const PrefixCache &) = delete;
  PrefixCache &operator=(const PrefixCache &) = delete;

  // Lexicographically sorted keys form a compact radix table. At depth d
  // all keys matching the first d tokens occupy a contiguous interval.
  // Narrow it on the next token, comparing only that column of the keys.
  Match find(const Tokens &prompt) const { return find(prompt, identity_); }

  Match find(const Tokens &prompt, const std::string &identity) const {
    Match best;
    if (identity != identity_ || prompt.empty())
      return best;
    auto first = sorted_.begin(), last = sorted_.end();
    for (size_t d = 0;
         d < prompt.size() - (shiftedKey_ ? 0 : 1) && first != last; ++d) {
      const int64_t token = prompt[d];
      first = std::lower_bound(first, last, token, [d](It it, int64_t t) {
        return it->key.size() == d || it->key[d] < t;
      });
      last = std::upper_bound(first, last, token,
                              [d](int64_t t, It it) { return t < it->key[d]; });
      // A terminal (if present) sorts first in its prefix interval. A
      // recurrent snapshot can only restore its own complete terminal.
      if (first != last) {
        const size_t length = restorablePrefixLength(
            d + 1, (*first)->key.size(), hybrid_, shiftedKey_);
        if (length)
          best = {(*first)->id, length};
      }
    }
    return best;
  }

  const Snapshot *get(uint64_t id, const Tokens **key = nullptr) {
    auto it = byId(id);
    if (it == lru_.end() || !it->state)
      return nullptr;
    if (key)
      *key = &it->key;
    lru_.splice(lru_.begin(), lru_, it);
    return &*it->state;
  }

  // Check the whole entry before allocating or distributing its token key.
  bool canFit(size_t tokens, uint64_t snapshotBytes) const {
    if (tokens <= size_t(shiftedKey_) || !capacity_)
      return false;
    const size_t available = limit_ - indexBytes_ - nodeBytes;
    return tokens <= available / sizeof(int64_t) &&
           snapshotBytes <= available - tokens * sizeof(int64_t);
  }

  // Reserve before constructing a potentially large state. An oversized
  // candidate leaves all existing entries intact. A reserved entry is
  // invisible until insert() publishes it; erase() cancels the reservation.
  bool prepare(uint64_t id, const Tokens &key, size_t snapshotBytes) {
    if (!id || !canFit(key.size(), snapshotBytes))
      return false;
    const size_t cost =
        nodeBytes + key.size() * sizeof(int64_t) + snapshotBytes;
    erase(id);
    auto duplicate = std::find_if(lru_.begin(), lru_.end(),
                                  [&](const Entry &e) { return e.key == key; });
    if (duplicate != lru_.end())
      remove(duplicate);
    while (lru_.size() >= capacity_ || cost > limit_ - bytes())
      remove(std::prev(lru_.end()));
    lru_.emplace_front(id, key, cost);
    entryBytes_ += cost;
    return true;
  }

  void insert(uint64_t id, const Tokens &key, size_t snapshotBytes,
              Snapshot &&state) {
    auto it = byId(id);
    if (it == lru_.end() || it->state || it->key != key ||
        it->cost - nodeBytes - it->key.size() * sizeof(int64_t) !=
            snapshotBytes)
      throw std::logic_error(
          "prefix cache insert without matching reservation");
    it->state.emplace(std::move(state));
    sorted_.insert(keyPosition(key), it);
  }

  void erase(uint64_t id) {
    auto it = byId(id);
    if (it != lru_.end())
      remove(it);
  }

  size_t size() const { return sorted_.size(); }
  size_t bytes() const { return entryBytes_ + indexBytes_; }

private:
  struct Entry {
    Entry(uint64_t id, const Tokens &key, size_t cost)
        : key(key), id(id), cost(cost) {}
    Tokens key;
    uint64_t id;
    size_t cost;
    std::optional<Snapshot> state;
  };
  using List = std::list<Entry>;
  using It = typename List::iterator;
  // The payload charge covers external snapshot storage. Account also for
  // the key, the embedded Snapshot and the two links of the LRU list node.
  static constexpr size_t nodeBytes = sizeof(Entry) + 2 * sizeof(void *);

  It byId(uint64_t id) {
    return std::find_if(lru_.begin(), lru_.end(),
                        [id](const Entry &entry) { return entry.id == id; });
  }

  typename std::vector<It>::iterator keyPosition(const Tokens &key) {
    return std::lower_bound(sorted_.begin(), sorted_.end(), key,
                            [](It it, const Tokens &k) { return it->key < k; });
  }

  void remove(It it) {
    if (it->state)
      sorted_.erase(keyPosition(it->key));
    entryBytes_ -= it->cost;
    lru_.erase(it);
  }

  const size_t limit_;
  const bool hybrid_;
  const std::string identity_;
  const bool shiftedKey_;
  size_t capacity_ = 0;
  size_t indexBytes_ = 0;
  size_t entryBytes_ = 0;
  List lru_; // most recently used first
  std::vector<It> sorted_;
};

#endif
