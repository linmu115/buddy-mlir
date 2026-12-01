// SPDX-License-Identifier: Apache-2.0
#include "DiskPrefixCache.h"
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

using buddy::runtime::pipeline::detail::DiskPrefixCache;
namespace fs = std::filesystem;

namespace {
struct SmallStage : Stage {
  StageConfig config{0, 1, 1, 128, 1, 32, 31, ActivationType::F32, 4};
  const StageConfig &configuration() const override { return config; }
  const uint16_t *prefill(void *) override { return nullptr; }
  const uint16_t *decode(void *, int) override { return nullptr; }
  size_t prefixSnapshotBytes(int) const override { return 400; }
};
void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  SmallStage stage;
  // 104 bytes of header, eight bytes of key and 400 bytes of state.
  constexpr size_t budget = 2 * (104 + 8 + 400);
  DiskPrefixCache disk(argv[1], budget, "test-plan", stage.config, 0, false);
  StagePrefixSnapshot state{&stage, 1, std::vector<float>(100, 3.25f), {}};
  disk.store({1}, state);
  disk.store({2}, state);
  auto coldFile = disk.find({2, 7}, true);
  check(coldFile.matched == 1, "second checkpoint missing");
  // Force a deterministic old timestamp for both files. Reading 1 refreshes
  // its access order; publishing 3 must evict 2.
  for (const auto &entry : fs::directory_iterator(argv[1]))
    fs::last_write_time(entry.path(), fs::file_time_type::clock::now() -
                                          std::chrono::hours(1));
  disk.touch({1}); // same operation as a successful RAM hit
  disk.store({3}, state);
  check(disk.load({1}, stage) && !disk.load({2}, stage) &&
            disk.load({3}, stage),
        "LRU failed to preserve the refreshed checkpoint");

  auto writeAll = [&]() {
    for (int i = 0; i != 24; ++i) {
      state.state.assign(100, float(i));
      disk.store({i}, state);
      auto got = disk.load({i}, stage);
      // An independent process is free to evict this file at any time.
      if (got)
        check(got->state == state.state, "torn concurrent checkpoint");
    }
  };
  pid_t pid = fork();
  check(pid >= 0, "fork failed");
  if (!pid) {
    writeAll();
    _exit(0);
  }
  writeAll();
  int status;
  check(waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
            WEXITSTATUS(status) == 0,
        "concurrent writer failed");
  size_t bytes = 0, count = 0;
  for (const auto &entry : fs::directory_iterator(argv[1])) {
    check(entry.path().extension() == ".bpkv", "temporary cache file survived");
    bytes += entry.file_size();
    ++count;
  }
  check(bytes <= budget && count == 2, "shared budget exceeded");
  auto last = disk.load({23}, stage);
  check(last && last->state == state.state,
        "final checkpoint was not published");
}
