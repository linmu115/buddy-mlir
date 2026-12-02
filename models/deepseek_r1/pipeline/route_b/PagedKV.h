// Host-owned KV state for one full-attention layer and one stream.
// The paged host and DSO entry points are built with this same header.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace buddy::runtime::pipeline {

enum class KvDtype { F32, F16, Q8_0 };

struct Q8Block {
  static constexpr int width = 32;
  uint16_t scale; // IEEE binary16
  int8_t values[width];
};
static_assert(sizeof(Q8Block) == 34);
enum class KvEvict { None, Sink, H2O };

struct KvOptions {
  KvDtype dtype = KvDtype::F32;
  KvEvict evict = KvEvict::None;
  int window = 0;
  int sink = 0;

  std::string identity(int context = 0) const {
    return std::to_string(int(dtype)) + "/" + std::to_string(int(evict)) + "/" +
           std::to_string(window) + "/" + std::to_string(sink) + "/" +
           std::to_string(context);
  }
};

class PagedKV {
  static constexpr int pageTokens = 256;

  struct FreePage {
    void operator()(std::byte *p) const { std::free(p); }
  };
  using Page = std::unique_ptr<std::byte, FreePage>;

  // H2O directories are in chronological order, even when physical slots
  // diverge across heads. Sink-only and unlimited caches need no directory.
  struct Entry {
    int64_t position;
    int physical;
    float score;
  };
  using Directory = std::vector<std::vector<Entry>>;

  // A verifier step can overwrite only one vector pair per head. Snapshot
  // H2O metadata for exact restoration of rounded cumulative probabilities.
  // The committed KV prefix is never copied.
  struct Undo {
    Directory directory;
    std::vector<int> physical;
    std::vector<std::byte> evicted;
    int ringOffset;
  };

  int heads_, dim_;
  KvOptions options_;
  size_t rowBytes_, pageBytes_;
  std::vector<Page> pages_;
  int64_t next_ = 0;
  int ringOffset_ = 0;
  Directory directory_;
  std::vector<Undo> undo_;
  int64_t verifyStart_ = -1;
  bool timing_;
  uint64_t attentionNanos_ = 0;

  static size_t checkedProduct(size_t a, size_t b) {
    if (a && b > std::numeric_limits<size_t>::max() / a)
      throw std::length_error("KV page size overflow");
    return a * b;
  }

  static size_t pageCount(int size) {
    return (size_t(size) + pageTokens - 1) / pageTokens;
  }

  Page allocatePage() const {
    void *raw = nullptr;
    if (posix_memalign(&raw, 64, pageBytes_) != 0)
      throw std::bad_alloc();
    return Page(static_cast<std::byte *>(raw));
  }

  // Process-local checkpoint ABI. Copy only initialized physical rows, in
  // page / K-or-V / head order. The ring cursor or per-head directory maps
  // these bytes back to their original chronological order.
  struct SnapshotHeader {
    int64_t next;
    int32_t heads, dim, dtype, eviction, window, sink, ringOffset, version;
  };

  template <typename Copy> void visitPagePayload(Copy copy) const {
    for (size_t p = 0; p < pages_.size(); ++p) {
      const int first = int(p * pageTokens);
      const size_t length = rowBytes_ * std::min(pageTokens, size() - first);
      for (int value = 0; value < 2; ++value)
        for (int h = 0; h < heads_; ++h)
          copy(address(h, first, value), length);
    }
  }

  std::byte *address(int head, int physical, bool value) const {
    const size_t row =
        (size_t(value) * heads_ + head) * pageTokens + physical % pageTokens;
    return pages_[physical / pageTokens].get() + row * rowBytes_;
  }

  int physical(int head, int index) const {
    if (scoring())
      return directory_[head][index].physical;
    if (!ringOffset_ || index < options_.sink)
      return index;
    // Compare before addition so even a near-INT_MAX window cannot overflow.
    const int wrapAt = options_.window - ringOffset_;
    return index < wrapAt ? index + ringOffset_
                          : options_.sink + (index - wrapAt);
  }

  int victimIndex(int head) const {
    if (!scoring())
      return options_.sink;
    // There are H+1 eligible middle entries before this append. The
    // incoming row is one of the R recent tokens; on ties evict the oldest.
    const int heavy = (options_.window - options_.sink) / 2;
    const auto first = directory_[head].begin() + options_.sink;
    const auto last = first + heavy + 1;
    return int(std::min_element(first, last,
                                [](const Entry &a, const Entry &b) {
                                  return a.score < b.score;
                                }) -
               directory_[head].begin());
  }

  void saveUndo(bool replacing) {
    Undo saved{directory_, {}, {}, ringOffset_};
    if (replacing) {
      saved.physical.resize(heads_);
      saved.evicted.resize(size_t(2) * heads_ * rowBytes_);
      for (int h = 0; h < heads_; ++h) {
        const int slot = physical(h, victimIndex(h));
        saved.physical[h] = slot;
        auto *bytes = saved.evicted.data() + size_t(2) * h * rowBytes_;
        std::memcpy(bytes, address(h, slot, false), rowBytes_);
        std::memcpy(bytes + rowBytes_, address(h, slot, true), rowBytes_);
      }
    }
    undo_.push_back(std::move(saved));
  }

  void restoreUndo() {
    Undo &saved = undo_.back();
    for (size_t h = 0; h < saved.physical.size(); ++h) {
      const int slot = saved.physical[h];
      const auto *bytes = saved.evicted.data() + 2 * h * rowBytes_;
      std::memcpy(address(int(h), slot, false), bytes, rowBytes_);
      std::memcpy(address(int(h), slot, true), bytes + rowBytes_, rowBytes_);
    }
    directory_.swap(saved.directory);
    ringOffset_ = saved.ringOffset;
    --next_;
    undo_.pop_back();
  }

public:
  PagedKV(int heads, int headDim, KvOptions options = {})
      : heads_(heads), dim_(headDim), options_(options),
        timing_(timingEnabled()) {
    if (heads <= 0 || headDim <= 0)
      throw std::invalid_argument("invalid KV head shape");
    if (options.evict == KvEvict::None) {
      if (options.window || options.sink)
        throw std::invalid_argument("unbounded KV does not take a window/sink");
    } else if (options.sink < 0 || options.window <= options.sink) {
      throw std::invalid_argument(
          "KV window must exceed nonnegative sink size");
    }
    if (options.dtype == KvDtype::Q8_0) {
      const size_t blocks =
          (size_t(headDim) + Q8Block::width - 1) / Q8Block::width;
      rowBytes_ = checkedProduct(blocks, sizeof(Q8Block));
    } else {
      rowBytes_ =
          checkedProduct(headDim, half() ? sizeof(uint16_t) : sizeof(float));
    }
    pageBytes_ = checkedProduct(checkedProduct(size_t(2) * pageTokens, heads),
                                rowBytes_);
    if (scoring())
      directory_.resize(heads);
  }

  int heads() const { return heads_; }
  int dim() const { return dim_; }
  KvDtype dtype() const { return options_.dtype; }
  bool half() const { return options_.dtype == KvDtype::F16; }
  bool scoring() const { return options_.evict == KvEvict::H2O; }
  int64_t nextPosition() const { return next_; }
  int size() const {
    return options_.window ? int(std::min<int64_t>(next_, options_.window))
                           : int(next_);
  }
  size_t pages() const { return pages_.size(); }
  size_t bytes() const { return pages() * pageBytes_; }
  static bool timingEnabled() {
    const char *env = std::getenv("BUDDY_KV_TIMING");
    return env && *env && std::strcmp(env, "0") != 0;
  }

  bool timing() const { return timing_; }
  uint64_t attentionNanos() const { return attentionNanos_; }
  void addAttentionNanos(uint64_t elapsed) { attentionNanos_ += elapsed; }

  const void *key(int head, int index) const {
    return address(head, physical(head, index), false);
  }
  void *key(int head, int index) {
    return address(head, physical(head, index), false);
  }
  const void *value(int head, int index) const {
    return address(head, physical(head, index), true);
  }
  void *value(int head, int index) {
    return address(head, physical(head, index), true);
  }
  int64_t position(int head, int index) const {
    if (scoring())
      return directory_[head][index].position;
    return index < options_.sink ? index : (next_ - size()) + index;
  }
  float score(int head, int index) const {
    return scoring() ? directory_[head][index].score : 0.f;
  }
  // The kernel assigns each KV head's score updates to a single writer.
  void addScore(int head, int index, float mass) {
    directory_[head][index].score += mass;
  }

  void append(int64_t position) {
    if (position != next_ || next_ == std::numeric_limits<int64_t>::max() ||
        (!options_.window && next_ == std::numeric_limits<int>::max()))
      throw std::out_of_range("invalid paged KV append position");
    const int count = size();
    const bool replacing = options_.window && count == options_.window;
    const bool newPage = !replacing && count % pageTokens == 0;
    Page page;
    if (newPage) {
      // Leave unused rows untouched. A successful append is filled by the
      // kernel before any attention reader can observe the new token.
      page = allocatePage();
      if (pages_.size() == pages_.capacity())
        pages_.reserve(std::max(size_t(1), pages_.size() * 2));
    }
    if (scoring() && !replacing)
      for (auto &entries : directory_)
        if (entries.size() == entries.capacity()) {
          size_t capacity = std::max(size_t(1), entries.size() * 2);
          entries.reserve(std::min(capacity, size_t(options_.window)));
        }
    // Finish throwing allocations before changing the logical sequence.
    if (verifyStart_ >= 0 && options_.window)
      saveUndo(replacing);
    if (newPage)
      pages_.push_back(std::move(page));
    if (scoring()) {
      for (int h = 0; h < heads_; ++h) {
        auto &entries = directory_[h];
        int slot = count;
        if (replacing) {
          auto victim = entries.begin() + victimIndex(h);
          slot = victim->physical;
          entries.erase(victim);
        }
        entries.push_back({position, slot, 0.f});
      }
    } else if (replacing) {
      if (++ringOffset_ == options_.window - options_.sink)
        ringOffset_ = 0;
    }
    ++next_;
  }

  void beginVerify() {
    if (verifyStart_ >= 0)
      throw std::logic_error("KV verification already active");
    verifyStart_ = next_;
  }

  void commitPrefix(int64_t nextPosition) {
    if (nextPosition < 0 || nextPosition > next_ ||
        (verifyStart_ >= 0 && nextPosition < verifyStart_) ||
        (options_.window && nextPosition < next_ && verifyStart_ < 0))
      throw std::out_of_range("invalid paged KV rollback");
    if (options_.window) {
      while (next_ > nextPosition)
        restoreUndo();
    } else {
      next_ = nextPosition;
    }
    undo_.clear();
    verifyStart_ = -1;
    pages_.resize(pageCount(size()));
  }

  void clear() {
    pages_.clear();
    undo_.clear();
    for (auto &entries : directory_)
      std::vector<Entry>().swap(entries);
    next_ = 0;
    ringOffset_ = 0;
    verifyStart_ = -1;
    attentionNanos_ = 0;
  }

  size_t snapshotBytes(int position) const {
    if (position < 0)
      throw std::out_of_range("negative KV checkpoint position");
    const size_t retained =
        options_.window ? std::min(position, options_.window) : position;
    const size_t perHead = 2 * rowBytes_ + (scoring() ? sizeof(Entry) : 0);
    const size_t data =
        checkedProduct(checkedProduct(retained, heads_), perHead);
    if (data > SIZE_MAX - sizeof(SnapshotHeader))
      throw std::length_error("KV checkpoint size overflow");
    return sizeof(SnapshotHeader) + data;
  }

  void writeSnapshot(std::byte *out, int position) const {
    if (verifyStart_ >= 0 || next_ != position)
      throw std::logic_error("KV checkpoint requires a committed boundary");
    SnapshotHeader header{next_,
                          heads_,
                          dim_,
                          int(options_.dtype),
                          int(options_.evict),
                          options_.window,
                          options_.sink,
                          ringOffset_,
                          1};
    auto write = [&](const void *data, size_t bytes) {
      if (bytes)
        std::memcpy(out, data, bytes);
      out += bytes;
    };
    write(&header, sizeof(header));
    for (const auto &entries : directory_)
      write(entries.data(), entries.size() * sizeof(Entry));
    visitPagePayload(write);
  }

  // The caller checks the serialized length using snapshotBytes(). Allocate
  // all pages privately before installing this cache in a live slot.
  PagedKV readSnapshot(const std::byte *in, int position) const {
    auto read = [&](void *data, size_t bytes) {
      if (bytes)
        std::memcpy(data, in, bytes);
      in += bytes;
    };
    SnapshotHeader header{};
    read(&header, sizeof(header));
    const int ring =
        options_.evict == KvEvict::Sink && position > options_.window
            ? (position - options_.window) % (options_.window - options_.sink)
            : 0;
    if (header.version != 1 || header.next != position ||
        header.heads != heads_ || header.dim != dim_ ||
        header.dtype != int(options_.dtype) ||
        header.eviction != int(options_.evict) ||
        header.window != options_.window || header.sink != options_.sink ||
        header.ringOffset != ring)
      throw std::invalid_argument("incompatible paged KV checkpoint");
    PagedKV cache(heads_, dim_, options_);
    cache.next_ = position;
    cache.ringOffset_ = ring;
    const int count = cache.size();
    for (auto &entries : cache.directory_) {
      entries.resize(count);
      read(entries.data(), entries.size() * sizeof(Entry));
      int64_t previous = -1;
      for (const Entry &entry : entries) {
        if (entry.physical < 0 || entry.physical >= count ||
            entry.position <= previous || entry.position >= position)
          throw std::invalid_argument("invalid H2O checkpoint directory");
        previous = entry.position;
      }
    }
    cache.pages_.reserve(pageCount(count));
    while (cache.pages_.size() < pageCount(count))
      cache.pages_.push_back(cache.allocatePage());
    cache.visitPagePayload(read);
    return cache;
  }

  bool sameState(const PagedKV &other) const {
    if (heads_ != other.heads_ || dim_ != other.dim_ ||
        options_.dtype != other.options_.dtype ||
        options_.evict != other.options_.evict ||
        options_.sink != other.options_.sink ||
        options_.window != other.options_.window || next_ != other.next_)
      return false;
    for (int h = 0; h < heads_; ++h)
      for (int i = 0; i < size(); ++i) {
        if (position(h, i) != other.position(h, i) ||
            score(h, i) != other.score(h, i) ||
            std::memcmp(key(h, i), other.key(h, i), rowBytes_) ||
            std::memcmp(value(h, i), other.value(h, i), rowBytes_))
          return false;
      }
    return true;
  }
};
} // namespace buddy::runtime::pipeline
