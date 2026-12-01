// SPDX-License-Identifier: Apache-2.0
#include "DiskPrefixCache.h"
#include "TemplateBundle.h"
#include "buddy/runtime/pipeline/PrefixCache.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <openssl/evp.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>

namespace buddy::runtime::pipeline::detail {
namespace {
using Digest = DiskPrefixCache::Digest;
using Tokens = DiskPrefixCache::Tokens;
namespace fs = std::filesystem;

// The embedded paged ABI uses native endian floats/integers. The endian
// marker rejects incompatible hosts. All variable lengths are file-checked.
struct Header {
  char magic[4] = {'B', 'P', 'K', 'V'};
  uint32_t version = 1;
  uint32_t endian = 0x01020304;
  uint32_t position = 0;
  uint64_t tokenCount = 0, flatBytes = 0, pageBytes = 0;
  Digest identity{}, checksum{};
};
static_assert(sizeof(Header) == 104);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct File {
  int fd;
  explicit File(int fd) : fd(fd) {}
  ~File() {
    if (fd >= 0)
      close(fd);
  }
  File(const File &) = delete;
};

// Each operation opens a distinct directory descriptor. flock serializes
// publication/eviction across independent processes sharing the directory.
struct DirLock : File {
  explicit DirLock(const fs::path &dir, int mode)
      : File(open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)) {
    while (fd >= 0 && flock(fd, mode) < 0) {
      if (errno == EINTR)
        continue;
      close(fd);
      fd = -1;
    }
  }
};

class Sha256 {
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(),
                                                              EVP_MD_CTX_free};
  static void check(int ok) {
    if (ok != 1)
      throw std::runtime_error("prefix cache SHA-256 failure");
  }

public:
  Sha256() {
    if (!ctx)
      throw std::bad_alloc();
    check(EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr));
  }
  void add(const void *data, size_t n) {
    if (n)
      check(EVP_DigestUpdate(ctx.get(), data, n));
  }
  Digest finish() {
    Digest result{};
    check(EVP_DigestFinal_ex(ctx.get(), result.data(), nullptr));
    return result;
  }
};

std::string fileName(const Digest &identity, const Tokens &key) {
  Sha256 sha;
  sha.add(identity.data(), identity.size());
  sha.add(key.data(), key.size() * sizeof(int64_t));
  return hexDigest(sha.finish().data()) + ".bpkv";
}

bool cacheFile(const std::string &name) {
  return name.size() == 69 && name.compare(64, 5, ".bpkv") == 0 &&
         name.find_first_not_of("0123456789abcdef") == 64;
}

bool readPart(int fd, void *data, size_t n, off_t &offset) {
  auto *p = static_cast<char *>(data);
  while (n) {
    auto got = pread(fd, p, std::min<size_t>(n, 1U << 30), offset);
    if (got < 0 && errno == EINTR)
      continue;
    if (got <= 0)
      return false;
    p += got;
    offset += got;
    n -= size_t(got);
  }
  return true;
}

bool writePart(int fd, const void *data, size_t n) {
  auto *p = static_cast<const char *>(data);
  while (n) {
    auto sent = write(fd, p, std::min<size_t>(n, 1U << 30));
    if (sent < 0 && errno == EINTR)
      continue;
    if (sent <= 0)
      return false;
    p += sent;
    n -= size_t(sent);
  }
  return true;
}

bool readKey(int fd, const Digest &identity, size_t budget, int context,
             bool shifted, Header &h, Tokens &key, off_t &offset) {
  struct stat st;
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) ||
      st.st_size < off_t(sizeof(h)) || uint64_t(st.st_size) > budget ||
      !readPart(fd, &h, sizeof(h), offset) || std::memcmp(h.magic, "BPKV", 4) ||
      h.version != 1 || h.endian != 0x01020304 || h.identity != identity ||
      !h.position || h.position > uint32_t(context) ||
      h.tokenCount != uint64_t(h.position) + shifted ||
      h.flatBytes % sizeof(float))
    return false;
  uint64_t remain = uint64_t(st.st_size) - sizeof(h);
  if (h.tokenCount > remain / sizeof(int64_t))
    return false;
  remain -= h.tokenCount * sizeof(int64_t);
  if (h.flatBytes > remain || h.pageBytes != remain - h.flatBytes)
    return false;
  key.resize(h.tokenCount);
  return readPart(fd, key.data(), key.size() * sizeof(int64_t), offset);
}

Digest checksum(const Header &h, const Tokens &key,
                const StagePrefixSnapshot &snapshot) {
  Sha256 sha;
  sha.add(&h, offsetof(Header, checksum));
  sha.add(key.data(), key.size() * sizeof(int64_t));
  sha.add(snapshot.state.data(), h.flatBytes);
  sha.add(snapshot.paged.data(), h.pageBytes);
  return sha.finish();
}

// Called under the directory's exclusive lock. Include every rank/model in
// the budget and clean temporary files from interrupted writers.
void trim(const fs::path &dir, size_t budget, const fs::path &newest = {}) {
  struct Item {
    fs::path path;
    timespec last;
    uint64_t bytes;
  };
  std::vector<Item> items;
  uint64_t total = 0;
  for (auto &entry : fs::directory_iterator(dir)) {
    auto name = entry.path().filename().string();
    if (name.size() == 80 && name.substr(69, 5) == ".tmp." &&
        cacheFile(name.substr(0, 69))) {
      unlink(entry.path().c_str());
      continue;
    }
    struct stat st;
    if (!cacheFile(name) || lstat(entry.path().c_str(), &st) ||
        !S_ISREG(st.st_mode))
      continue;
    items.push_back({entry.path(), st.st_mtim, uint64_t(st.st_size)});
    total += st.st_size;
  }
  if (total <= budget)
    return;
  std::sort(items.begin(), items.end(), [](auto &a, auto &b) {
    return std::tie(a.last.tv_sec, a.last.tv_nsec, a.path) <
           std::tie(b.last.tv_sec, b.last.tv_nsec, b.path);
  });
  for (auto &item : items) {
    if (item.path != newest && unlink(item.path.c_str()) == 0)
      total -= item.bytes;
    if (total <= budget)
      break;
  }
}
} // namespace

DiskPrefixCache::DiskPrefixCache(const std::string &directory, size_t budget,
                                 const std::string &identity,
                                 const StageConfig &config, int rank,
                                 bool shifted)
    : budget_(budget), context_(config.context), shifted_(shifted) {
  if (directory.empty() || !budget)
    return;
  try {
    fs::create_directories(directory);
    DirLock lock(directory, LOCK_EX);
    if (lock.fd < 0)
      return;
    trim(directory, budget);
    Sha256 sha;
    sha.add(identity.data(), identity.size());
    const int32_t layout[] = {rank,
                              config.startLayer,
                              config.endLayer,
                              config.context,
                              config.activationWidth,
                              int32_t(config.dtype),
                              config.prefillChunk,
                              int32_t(shifted)};
    sha.add(layout, sizeof(layout));
    identity_ = sha.finish();
    dir_ = directory;
  } catch (const std::exception &) {
    // An optional SSD may be unavailable; the RAM cache remains usable.
  }
}

DiskPrefixCache::Candidate DiskPrefixCache::find(const Tokens &prompt,
                                                 bool hybrid) const {
  Candidate best;
  if (!*this || prompt.size() < 2)
    return best;
  try {
    DirLock lock(dir_, LOCK_SH);
    if (lock.fd < 0)
      return best;
    for (auto &entry : fs::directory_iterator(dir_)) {
      auto name = entry.path().filename().string();
      if (!cacheFile(name))
        continue;
      File f(open(entry.path().c_str(),
                  O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
      Tokens key;
      Header h;
      off_t offset = 0;
      if (!readKey(f.fd, identity_, budget_, context_, shifted_, h, key,
                   offset) ||
          fileName(identity_, key) != name)
        continue;
      const size_t max = std::min(key.size(), prompt.size() - !shifted_);
      size_t n =
          std::mismatch(key.begin(), key.begin() + max, prompt.begin()).first -
          key.begin();
      const size_t matched =
          restorablePrefixLength(n, key.size(), hybrid, shifted_);
      if (matched > best.matched)
        best = {std::move(key), matched};
    }
  } catch (const std::exception &) {
  }
  return best;
}

std::optional<StagePrefixSnapshot> DiskPrefixCache::load(const Tokens &key,
                                                         Stage &stage) const {
  if (!*this)
    return {};
  try {
    DirLock lock(dir_, LOCK_SH);
    if (lock.fd < 0)
      return {};
    File f(openat(lock.fd, fileName(identity_, key).c_str(),
                  O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK));
    Header h;
    off_t offset = 0;
    Tokens stored;
    if (!readKey(f.fd, identity_, budget_, context_, shifted_, h, stored,
                 offset) ||
        stored != key ||
        h.flatBytes + h.pageBytes != stage.prefixSnapshotBytes(h.position))
      return {};
    StagePrefixSnapshot snap{&stage, int(h.position),
                             std::vector<float>(h.flatBytes / sizeof(float)),
                             std::vector<std::byte>(h.pageBytes)};
    if (!readPart(f.fd, snap.state.data(), h.flatBytes, offset) ||
        !readPart(f.fd, snap.paged.data(), h.pageBytes, offset) ||
        checksum(h, key, snap) != h.checksum)
      return {};
    futimens(f.fd, nullptr);
    return snap;
  } catch (const std::exception &) {
    return {};
  }
}

// RAM hits also refresh the corresponding disk entry: a process restart
// should retain the most recently used prefixes across both cache tiers.
void DiskPrefixCache::touch(const Tokens &key) const {
  if (!*this)
    return;
  try {
    DirLock lock(dir_, LOCK_SH);
    if (lock.fd >= 0)
      utimensat(lock.fd, fileName(identity_, key).c_str(), nullptr,
                AT_SYMLINK_NOFOLLOW);
  } catch (const std::exception &) {
    // The disk copy is optional and may already have been evicted.
  }
}

void DiskPrefixCache::store(const Tokens &key,
                            const StagePrefixSnapshot &snap) const {
  if (!*this)
    return;
  try {
    Header h;
    h.identity = identity_;
    h.position = snap.position;
    h.tokenCount = key.size();
    h.flatBytes = snap.state.size() * sizeof(float);
    h.pageBytes = snap.paged.size();
    const size_t overhead = sizeof(h) + key.size() * sizeof(int64_t);
    if (overhead > budget_ || h.flatBytes > budget_ - overhead ||
        h.pageBytes > budget_ - overhead - h.flatBytes)
      return;
    h.checksum = checksum(h, key, snap);
    const auto final = dir_ / fileName(identity_, key);
    auto tmp = final.string() + ".tmp.XXXXXX";
    DirLock lock(dir_, LOCK_EX);
    if (lock.fd < 0)
      return;
    File f(mkostemp(tmp.data(), O_CLOEXEC));
    if (f.fd < 0)
      return;
    if (!writePart(f.fd, &h, sizeof(h)) ||
        !writePart(f.fd, key.data(), key.size() * sizeof(int64_t)) ||
        !writePart(f.fd, snap.state.data(), h.flatBytes) ||
        !writePart(f.fd, snap.paged.data(), h.pageBytes) || fdatasync(f.fd) ||
        rename(tmp.c_str(), final.c_str())) {
      unlink(tmp.c_str());
      return;
    }
    trim(dir_, budget_, final);
    fsync(lock.fd);
  } catch (const std::exception &) {
  }
}
} // namespace buddy::runtime::pipeline::detail
