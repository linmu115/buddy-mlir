// SPDX-License-Identifier: Apache-2.0
#include "TemplateBundle.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

extern "C" {
using Microtask = void (*)(int32_t *, int32_t *, ...);
void __kmpc_push_num_threads(void *, int32_t, int32_t);
void __kmpc_fork_call(void *, int32_t, Microtask, ...);
void __kmpc_barrier(void *, int32_t);
void bj47_pool_options(int *, unsigned *);
void *bj47_gdn_tcm_acquire(size_t, int *);
void bj47_gdn_tcm_release(int);
unsigned bj47_test_tcm_region(void *, size_t);
// The test links Runtime.c without the production arena.
void buddy_arena_reset() {}
}

namespace {
void check(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}

void testWeightAdvice() {
  constexpr size_t bytes = 2u << 20;
  char path[] = "./r2-weight-XXXXXX";
  int fd = mkstemp(path);
  check(fd >= 0, "create temporary weight");
  unlink(path);
  check(ftruncate(fd, bytes) == 0, "size temporary weight");
  auto mapWeight = [&] {
    auto *address = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    check(address != MAP_FAILED, "map temporary weight");
    return address;
  };
  auto *reference = mapWeight(), *weight = mapWeight();
  close(fd);
  unsigned expected = 0;
#ifdef MADV_HUGEPAGE
  expected |= madvise(reference, bytes, MADV_HUGEPAGE) == 0 ? 1 : 0;
#endif
#ifdef MADV_WILLNEED
  expected |= madvise(reference, bytes, MADV_WILLNEED) == 0 ? 2 : 0;
#endif
  const auto accepted = buddy::runtime::adviseMappedWeights(weight, bytes);
  check(accepted == expected, "weight advice differs from Linux");
  check(buddy::runtime::adviseMappedWeights(static_cast<char *>(weight) + 1,
                                            bytes - 1) == 0,
        "unaligned mapping advice should fail harmlessly");
  check(!std::memcmp(reference, weight, bytes), "weight bytes changed");
  munmap(reference, bytes);
  munmap(weight, bytes);
  std::cout << "weight madvise accepted mask=" << accepted << '\n';
}

struct Region {
  std::array<cpu_set_t, 4> masks{};
  std::array<int, 4> cpu{};
  std::atomic<int> calls{0};
};

void recordTeam(int32_t *gtid, int32_t *btid, ...) {
  va_list args;
  va_start(args, btid);
  auto &r = *va_arg(args, Region *);
  va_end(args);
  const int id = *gtid;
  pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &r.masks[id]);
  r.cpu[id] = sched_getcpu();
  r.calls.fetch_add(1);
  // Multiple barriers allow a fast worker to reach the next generation while
  // a slow worker is still waking from the previous futex.
  for (int i = 0; i < 4; ++i)
    __kmpc_barrier(nullptr, id);
}

int topology(int cpu, const char *name) {
  std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                     "/topology/" + name);
  int id = -1;
  file >> id;
  return id;
}

void testWorkers(bool pin, const char *spin) {
  setenv("BJ47_PIN_CORES", pin ? "1" : "0", 1);
  setenv("BJ47_SPIN_US", spin, 1);
  setenv("BUDDY_THREAD_POOL_THREADS", "4", 1);
  setenv("OMP_STACKSIZE", "4M", 1);
  int pinSetting;
  unsigned spinUs;
  bj47_pool_options(&pinSetting, &spinUs);
  check(pinSetting == pin && spinUs == std::stoul(spin), "pool options");
  cpu_set_t allowed;
  check(!pthread_getaffinity_np(pthread_self(), sizeof allowed, &allowed),
        "read parent affinity");
  std::set<std::pair<int, int>> physical;
  int unknown = 0;
  for (int i = 0; i < CPU_SETSIZE; ++i) {
    if (!CPU_ISSET(i, &allowed))
      continue;
    int pkg = topology(i, "physical_package_id"), core = topology(i, "core_id");
    if (pkg < 0 || core < 0)
      ++unknown;
    else
      physical.emplace(pkg, core);
  }
  const int limit = pin ? int(physical.size()) + unknown : CPU_COUNT(&allowed);
  auto submit = [&](int n) {
    Region r;
    __kmpc_push_num_threads(nullptr, 0, n);
    __kmpc_fork_call(nullptr, 1, recordTeam, &r);
    const int active = r.calls.load();
    check(active == std::min(n, limit), "missing worker or duplicate dispatch");
    std::set<int> cpus;
    std::set<std::pair<int, int>> cores;
    for (int i = 0; i < active; ++i) {
      check(CPU_ISSET(r.cpu[i], &allowed), "worker escaped cpuset");
      if (pin) {
        check(CPU_COUNT(&r.masks[i]) == 1 && cpus.insert(r.cpu[i]).second,
              "worker not pinned to a distinct CPU");
        int pkg = topology(r.cpu[i], "physical_package_id");
        int core = topology(r.cpu[i], "core_id");
        check(pkg < 0 || core < 0 || cores.emplace(pkg, core).second,
              "SMT siblings selected");
      } else {
        check(CPU_EQUAL(&r.masks[i], &allowed), "default narrowed affinity");
      }
    }
    cpu_set_t after;
    pthread_getaffinity_np(pthread_self(), sizeof after, &after);
    check(CPU_EQUAL(&allowed, &after), "caller affinity not restored");
  };
  submit(2);
  submit(4);
  for (int i = 0; i < 40; ++i)
    submit(1 + i % 4);
  std::cout << "worker barriers completed, pin=" << pin << " spin_us=" << spinUs
            << '\n';
}

struct Output {
  alignas(64) std::array<float, 96> conv{};
  alignas(64) std::array<float, 64> state{};
  alignas(64) std::array<float, 512> prefill{};
  alignas(64) std::array<float, 8> decode{};
};

Output runGdn() {
  const auto *info =
      reinterpret_cast<const BJ47KernelInfoV2 *>(bj47_kernel_info_v1());
  check(info->base.role == 4 && info->base.chunk == 64 &&
            info->base.width == 8 && info->base.f32_elements == 512 &&
            info->state_a_elements == 96 && info->state_b_elements == 64,
        "GDN fixture shape changed");
  Output o;
  alignas(64) float input[512], weights[512];
  for (int i = 0; i < 512; ++i) {
    weights[i] = float((i % 11) - 4) / 32.f;
    input[i] = float(i % 13) / 8.f;
  }
  BJ47WeightsV1 w{weights, nullptr};
  BJ47FrameRowsV2 rows{8};
  BJ47FrameV1 frame{0, nullptr, nullptr, &rows};
  check(layer_prefill(&w, input, o.conv.data(), o.state.data(), &frame,
                      o.prefill.data()) == 0,
        "GDN prefill");
  rows.valid_rows = 1;
  frame.cache_position = 8;
  check(layer_decode(&w, input, o.conv.data(), o.state.data(), &frame,
                     o.decode.data()) == 0,
        "GDN decode");
  return o;
}

void checkGdn(const Output &a, const Output &b) {
  auto equal = [](const auto &x, const auto &y) {
    return std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
  };
  check(equal(a.state, b.state) && equal(a.conv, b.conv) &&
            equal(a.prefill, b.prefill) && equal(a.decode, b.decode),
        "TCM changed GDN outputs or recurrent state");
}

void testTcm() {
  constexpr size_t slot = 64u << 10;
  alignas(64) static std::array<unsigned char, 4 * slot> region;
  setenv("BJ47_USE_TCM", "1", 1);
  int ticket;
  bj47_test_tcm_region(nullptr, 0);
  check(!bj47_gdn_tcm_acquire(slot, &ticket), "missing device fallback");
  const Output host = runGdn();
  check(std::any_of(host.state.begin(), host.state.end(),
                    [](float value) { return value != 0.f; }),
        "empty reference GDN state");
  setenv("BJ47_USE_TCM", "0", 1);
  bj47_test_tcm_region(region.data(), region.size());
  check(!bj47_gdn_tcm_acquire(slot, &ticket), "TCM used without opt-in");
  setenv("BJ47_USE_TCM", "1", 1);
  bj47_test_tcm_region(region.data(), region.size());
  int second;
  void *a = bj47_gdn_tcm_acquire(slot, &ticket);
  void *b = bj47_gdn_tcm_acquire(slot, &second);
  check(a == region.data() + 2 * slot && b == region.data() + 3 * slot,
        "private CPU-local lease");
  int unused;
  check(!bj47_gdn_tcm_acquire(slot, &unused), "exhausted TCM fallback");
  checkGdn(host, runGdn());
  bj47_gdn_tcm_release(ticket);
  bj47_gdn_tcm_release(second);
  check(!bj47_gdn_tcm_acquire(slot + 1, &unused), "oversize TCM fallback");
  const Output local = runGdn();
  checkGdn(host, local);
  check(!std::memcmp(a, local.state.data(), sizeof(local.state)),
        "production GDN kernel did not use mock TCM");
  check(bj47_test_tcm_region(nullptr, 0) == 0, "unreleased TCM lease");
  std::cout << "GDN TCM/host prefill, decode and state are bit-identical\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 2, "missing spin setting");
    testWeightAdvice();
    testWorkers(std::stoul(argv[1]) != 0, argv[1]);
    testTcm();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
