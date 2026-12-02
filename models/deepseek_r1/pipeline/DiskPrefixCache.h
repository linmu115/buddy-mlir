// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "buddy/runtime/pipeline/Stage.h"
#include <array>
#include <filesystem>
#include <optional>

namespace buddy::runtime::pipeline::detail {

// One immutable file per prefix and rank. The SHA-256 key includes the
// model/plan/KV identity, rank-local layer range and exact checkpoint tokens.
// Each rank accesses its own local SSD; a shared directory is also supported.
class DiskPrefixCache {
public:
  using Tokens = std::vector<int64_t>;
  using Digest = std::array<unsigned char, 32>;
  struct Candidate {
    Tokens key;
    size_t matched = 0;
  };
  DiskPrefixCache(const std::string &directory, size_t budget,
                  const std::string &identity, const StageConfig &config,
                  int rank, bool shifted);
  explicit operator bool() const { return !dir_.empty(); }
  Candidate find(const Tokens &prompt, bool hybrid) const;
  std::optional<StagePrefixSnapshot> load(const Tokens &key,
                                          Stage &stage) const;
  void touch(const Tokens &key) const;
  void store(const Tokens &key, const StagePrefixSnapshot &snapshot) const;

private:
  std::filesystem::path dir_;
  size_t budget_;
  int context_;
  bool shifted_;
  Digest identity_{};
};

} // namespace buddy::runtime::pipeline::detail
