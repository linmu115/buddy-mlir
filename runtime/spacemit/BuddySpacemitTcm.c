//===- BuddySpacemitTcm.c - TCM of SpacemiT AI cores ----------------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// Linked into the model library of a buddy-codegen model whose spec sets
// "prefill_ime": true (docs/K3DeepSeekR1.md). SpacemiT specific: it uses the
// /dev/tcm device of SpacemiT's Linux kernel (drivers/misc/tcm.c in
// spacemit-com/linux-6.18), which maps blocks of TCM (tightly coupled SRAM)
// and tells which CPUs each block belongs to. Checked on the K3 only. Other
// near memories (GPU shared memory, Tenstorrent L1) are not reached through
// CPU loads this way and do not belong here.
//
// The IME prefill tiles of graph/transform/k3_w4.py read their activations
// from the TCM of the core pair they run on. On the K3 the 8 A100 cores have
// 8 blocks of 384 KiB, two per core pair (CPUs 8-9, 10-11, 12-13, 14-15). A
// core loads 1 KiB from its pair's TCM in ~9 ns whatever the other cores do,
// while cached loads share a cluster path that takes ~40 ns per KiB when 3 or
// 4 cores of a cluster load; the TCM of another pair is uncached
// (microseconds per KiB).
//
// A region is the TCM of the CPUs of one block: consecutive blocks of the
// same CPUs, contiguous in the mapping (on the K3, a core pair's 768 KiB).
// The kernels copy the activations of a call into every region
// (buddy_spacemit_tcm_pair) and each tile reads the copy of its own region
// (buddy_spacemit_tcm_here). Both return 0 when there is no TCM, it is not
// big enough, or another process holds it: the kernels then read the
// activations from memory, with the same results.
//
// The TCM is not shared between processes: the first model library that maps
// it takes an exclusive flock on /dev/tcm; others go without. Programs that
// use the TCM otherwise (e.g. SpacemiT's spine runtime) must not run at the
// same time.
//
// Environment:
//   BUDDY_SPACEMIT_TCM=0   do not use the TCM
//   BJ47_USE_TCM=1         reserve per-core-pair slots for Route B GDN
//
//===----------------------------------------------------------------------===//

#define _GNU_SOURCE
#include <fcntl.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef BUDDY_COMPONENT_RUNTIME
#define API __attribute__((visibility("default")))
#else
#define API __attribute__((visibility("hidden")))
#endif
#define MAX_REGIONS 16
#define MAX_CPUS 64

// drivers/misc/tcm.c
typedef struct {
  void *base;
  size_t block_size;
  size_t block_num;
} TcmInfo;
typedef struct {
  uint32_t block_id;
  uint32_t reserved;
  uint64_t phys;
  uint64_t size;
  uint64_t cpu_affinity_mask;
} TcmBlockInfo;
#define TCM_INFO_GET _IOR('c', 7, int)
#define TCM_BLOCK_INFO_GET _IOWR('c', 9, int)

static char *regionBase[MAX_REGIONS];
static size_t regionBytes[MAX_REGIONS];
static int numRegions;
static int cpuRegion[MAX_CPUS]; // -1: no TCM for this CPU
// The open /dev/tcm (it holds the lock) and its mapping, while in use.
static int tcmFd = -1;
static char *tcmMap;
static size_t tcmMapBytes;

#ifdef BUDDY_COMPONENT_RUNTIME
// A region's low portion remains available to generated IME kernels. Reserve
// disjoint 64 KiB slots at the top for the GDN head's mutable state. Sharing
// a core pair, unpinned callers and CPU migration cannot alias active leases.
#define GDN_SLOT_BYTES (64u << 10)
#define MAX_SLOTS 8
static int gdnEnabled;
static size_t gdnSlots[MAX_REGIONS];
#ifdef BUDDY_TCM_TEST
static int testRegionActive;
#endif
static _Atomic unsigned gdnBusy[MAX_REGIONS];

static void reserveGdnSlots(void) {
  const char *env = getenv("BJ47_USE_TCM");
  if (!env || strcmp(env, "1") != 0)
    return;
  for (int r = 0; r < numRegions; ++r) {
    if ((uintptr_t)(regionBase[r] + regionBytes[r]) % 64)
      continue;
    size_t cpus = 0;
    for (int c = 0; c < MAX_CPUS; ++c)
      cpus += cpuRegion[c] == r;
    // Keep at least half of each region for the legacy pair/here API.
    size_t n = regionBytes[r] / (2 * GDN_SLOT_BYTES);
    if (n > cpus)
      n = cpus;
    if (n > MAX_SLOTS)
      n = MAX_SLOTS;
    gdnSlots[r] = n;
    gdnEnabled |= n != 0;
    regionBytes[r] -= n * GDN_SLOT_BYTES;
  }
}

API void *bj47_gdn_tcm_acquire(size_t bytes, int *ticket) {
  if (!gdnEnabled || !bytes || bytes > GDN_SLOT_BYTES)
    return NULL;
  int cpu = sched_getcpu();
#ifdef BUDDY_TCM_TEST
  if (testRegionActive)
    cpu = 0; // Synthetic region 0 also works on hosts with CPU IDs >= 64.
#endif
  if (cpu < 0 || cpu >= MAX_CPUS || cpuRegion[cpu] < 0)
    return NULL;
  int r = cpuRegion[cpu];
  for (size_t i = 0; i < gdnSlots[r]; ++i) {
    unsigned bit = 1u << i;
    if (!(atomic_fetch_or_explicit(&gdnBusy[r], bit, memory_order_acquire) &
          bit)) {
      *ticket = r * MAX_SLOTS + (int)i;
      return regionBase[r] + regionBytes[r] + i * GDN_SLOT_BYTES;
    }
  }
  return NULL;
}

API void bj47_gdn_tcm_release(int ticket) {
  atomic_fetch_and_explicit(&gdnBusy[ticket / MAX_SLOTS],
                            ~(1u << (ticket % MAX_SLOTS)),
                            memory_order_release);
}
#endif

// No TCM: forget the regions, unmap, close (which releases the lock).
static void tcmRelease(void) {
  numRegions = 0;
  for (int c = 0; c < MAX_CPUS; c++)
    cpuRegion[c] = -1;
  if (tcmMap)
    munmap(tcmMap, tcmMapBytes);
  if (tcmFd >= 0)
    close(tcmFd);
  tcmFd = -1;
  tcmMap = NULL;
  tcmMapBytes = 0;
}

__attribute__((constructor)) static void tcmInit(void) {
  for (int c = 0; c < MAX_CPUS; c++)
    cpuRegion[c] = -1;
  const char *env = getenv("BUDDY_SPACEMIT_TCM");
  if (env && env[0] == '0')
    return;
#ifdef BJ47_FP32_COMPONENT
  env = getenv("BJ47_USE_TCM");
  if (!env || strcmp(env, "1") != 0)
    return;
#endif
  int fd = open("/dev/tcm", O_RDWR | O_CLOEXEC);
  if (fd < 0)
    return;
  TcmInfo info;
  if (ioctl(fd, TCM_INFO_GET, &info) || !info.block_size || !info.block_num ||
      info.block_num > UINT32_MAX ||
      info.block_size > SIZE_MAX / info.block_num ||
      flock(fd, LOCK_EX | LOCK_NB)) {
    close(fd);
    return;
  }
  // Block i is at i * block_size in the mapping. Consecutive blocks of the
  // same CPUs form a region.
  size_t total = info.block_size * info.block_num;
  char *map = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (map == MAP_FAILED) {
    close(fd);
    return;
  }
  tcmFd = fd;
  tcmMap = map;
  tcmMapBytes = total;
  uint64_t lastMask = 0;
  for (uint32_t b = 0; b < info.block_num; b++) {
    TcmBlockInfo block = {.block_id = b};
    if (ioctl(fd, TCM_BLOCK_INFO_GET, &block) || !block.cpu_affinity_mask ||
        block.size != info.block_size)
      goto fail;
    if (b > 0 && block.cpu_affinity_mask == lastMask) {
      regionBytes[numRegions - 1] += block.size;
    } else {
      if (numRegions == MAX_REGIONS)
        goto fail;
      regionBase[numRegions] = map + b * info.block_size;
      regionBytes[numRegions] = block.size;
      for (int c = 0; c < MAX_CPUS; c++)
        if (block.cpu_affinity_mask >> c & 1)
          cpuRegion[c] = numRegions;
      numRegions++;
    }
    lastMask = block.cpu_affinity_mask;
  }
#ifdef BUDDY_COMPONENT_RUNTIME
  reserveGdnSlots();
#endif
  // tcmFd stays open while the library is loaded: it holds the lock.
  return;
fail:
  tcmRelease();
}

// The model library may be unloaded (dlclose): release the TCM, so that the
// library loaded again (or another one) can take it.
__attribute__((destructor)) static void tcmFini(void) { tcmRelease(); }

// The kernels call buddy_spacemit_tcm_pair / buddy_spacemit_tcm_here; their
// lowering (-llvm-request-c-wrappers) makes those call the _mlir_ciface_
// functions.

// The address of region `region` if it exists, the kernels copy into at
// most `regions` regions and it has `bytes` bytes; else 0.
API int64_t _mlir_ciface_buddy_spacemit_tcm_pair(int64_t region,
                                                 int64_t regions,
                                                 int64_t bytes) {
  if (region < 0 || region >= numRegions || region >= regions ||
      (size_t)bytes > regionBytes[region])
    return 0;
  return (int64_t)(intptr_t)regionBase[region];
}

// buddy_spacemit_tcm_pair of the region of the CPU the caller runs on.
API int64_t _mlir_ciface_buddy_spacemit_tcm_here(int64_t regions,
                                                 int64_t bytes) {
  int cpu = sched_getcpu();
  if (cpu < 0 || cpu >= MAX_CPUS)
    return 0;
  return _mlir_ciface_buddy_spacemit_tcm_pair(cpuRegion[cpu], regions, bytes);
}

#ifdef BUDDY_TCM_TEST
// Provide synthetic mapped regions only to the allocator test. The lease
// implementation, capacity checks and GDN call site are production code.
API unsigned bj47_test_tcm_region(void *base, size_t bytes) {
  unsigned busy = atomic_load(&gdnBusy[0]);
  tcmRelease();
  gdnEnabled = 0;
  gdnSlots[0] = 0;
  testRegionActive = base != NULL;
  numRegions = base ? 1 : 0;
  if (base) {
    regionBase[0] = base;
    regionBytes[0] = bytes;
    for (int c = 0; c < MAX_CPUS; ++c)
      cpuRegion[c] = 0;
    reserveGdnSlots();
  }
  return busy;
}
#endif
