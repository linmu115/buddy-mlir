#include "TemplateBundle.h"
#include "buddy/runtime/pipeline/ActivationWire.h"
#include "buddy/runtime/pipeline/RouteB.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace buddy::runtime {
namespace {
size_t product(std::initializer_list<size_t> dims) {
  size_t n = 1;
  for (auto d : dims) {
    if (!d || n > SIZE_MAX / d)
      throw std::length_error("Route B buffer size overflow");
    n *= d;
  }
  return n;
}
// Sample at frame boundaries only when the benchmark observer is enabled.
long sampleSwapKiB() {
  std::ifstream status("/proc/self/status");
  std::string line;
  long kib;
  while (std::getline(status, line))
    if (std::sscanf(line.c_str(), "VmSwap: %ld kB", &kib) == 1)
      return kib;
  return -1;
}
struct Buffer {
  std::unique_ptr<float, decltype(&free)> ptr{nullptr, free};
  size_t bytes = 0;
  void allocate(size_t elements, bool zero = false) {
    bytes = product({elements, sizeof(float)});
    void *p = nullptr;
    if (posix_memalign(&p, 64, bytes))
      throw std::bad_alloc();
    ptr.reset(static_cast<float *>(p));
    if (zero)
      clear();
  }
  void clear() { std::memset(ptr.get(), 0, bytes); }
  float *data() const { return ptr.get(); }
};
struct Mapping {
  void *addr;
  size_t bytes;
  Mapping(const WeightEntry &e, bool thp) : bytes(e.bytes) {
    int fd = open(e.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
      throw std::runtime_error("open " + e.path.string());
    struct stat st{};
    bool valid = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
                 st.st_size >= 0 && static_cast<uint64_t>(st.st_size) == bytes;
    addr = valid ? mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0)
                 : MAP_FAILED;
    close(fd);
    if (addr == MAP_FAILED)
      throw std::runtime_error("weight length/mmap " + e.path.string());
    if (thp)
      adviseMappedWeights(addr, bytes);
  }
  Mapping(const Mapping &) = delete;
  ~Mapping() { munmap(addr, bytes); }
};
struct Library {
  using Handle = std::unique_ptr<void, int (*)(void *)>;
  Handle handle{nullptr, dlclose};
  const BJ47KernelInfoV1 *info = nullptr;
  const BJ47KernelInfoV2 *hybrid = nullptr;
  template <class T> T symbol(const char *name) {
    auto p = dlsym(handle.get(), name);
    if (!p)
      throw std::runtime_error(std::string(name) + ": " + dlerror());
    return reinterpret_cast<T>(p);
  }
  void open(const TemplateBundle &b, const std::string &role, unsigned id) {
    auto &e = b.kernels.at(role);
    std::ifstream input(e.path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != static_cast<std::streamoff>(e.bytes))
      throw std::runtime_error("kernel size: " + e.path.string());
    std::vector<char> code(e.bytes);
    input.seekg(0);
    if (!input.read(code.data(), code.size()) ||
        contentDigest(code.data(), code.size()) != e.digest)
      throw std::runtime_error("kernel digest: " + e.path.string());
    handle.reset(dlopen(e.path.c_str(), RTLD_LOCAL | RTLD_NOW));
    if (!handle)
      throw std::runtime_error(e.path.string() + ": " + dlerror());
    info = symbol<decltype(&bj47_kernel_info_v1)>("bj47_kernel_info_v1")();
    auto &c = b.config;
    const bool shard = b.tpRank >= 0 && (id == 4 || id == 5);
    const auto heads = shard ? b.bodyKvHeads : b.kvHeads;
    const auto infoBytes = b.hybrid ? sizeof(BJ47KernelInfoV2) : sizeof(*info);
    if (!info || info->struct_bytes != infoBytes || info->role != id ||
        info->abi_version != unsigned(e.abi) ||
        info->chunk != unsigned(c.prefillChunk) ||
        info->context != unsigned(c.context) ||
        info->width != unsigned(c.activationWidth) ||
        info->kv_heads != unsigned(heads) ||
        info->head_dim != unsigned(b.headDim) ||
        info->vocab_size != unsigned(c.vocabSize) ||
        hexDigest(info->layout_id) != e.layout ||
        hexDigest(info->shape_id) != (shard ? b.bodyShape : b.shape) ||
        info->aux_prefill_bytes || info->aux_decode_bytes ||
        !info->required_alignment || 64 % info->required_alignment ||
        (!b.hybrid &&
         info->rope_elements != (id == 2 ? unsigned(b.headDim) / 2 : 0)) ||
        (id == 1 && info->i8_elements))
      throw std::runtime_error("incompatible kernel descriptor: " + role);
    if (!b.hybrid)
      return;
    hybrid = reinterpret_cast<const BJ47KernelInfoV2 *>(info);
    const auto kv =
        product({size_t(c.context), size_t(heads), size_t(b.headDim)});
    const auto rope = hybrid->rotary_dim;
    const auto dtype = hybrid->embed_dtype;
    const bool validState =
        id == 4 ? hybrid->state_a_elements && hybrid->state_b_elements
        : (id == 5 || id == 6)
            ? hybrid->state_a_elements == kv && hybrid->state_b_elements == kv
            : !hybrid->state_a_elements && !hybrid->state_b_elements;
    const auto tableSize =
        product({size_t(c.vocabSize), size_t(c.activationWidth)});
    const bool validWeights =
        id == 1 ? (dtype == 1 && info->f32_elements == tableSize &&
                   !hybrid->f16_elements) ||
                      (dtype == 2 && hybrid->f16_elements == tableSize &&
                       !info->f32_elements)
                : dtype == 0 && !hybrid->f16_elements && info->f32_elements;
    if (!validState || !validWeights ||
        ((id == 5 || id == 6) ? !rope || rope > unsigned(b.headDim) ||
                                    rope % 2 || info->rope_elements != rope / 2
                              : rope || info->rope_elements))
      throw std::runtime_error("incompatible hybrid kernel descriptor: " +
                               role);
  }
};
struct Phase {
  decltype(&prepare_prefill) prepare;
  decltype(&embed_prefill) embed = nullptr;
  decltype(&embed_prefill_f16) embedF16 = nullptr;
  decltype(&lm_head_prefill) head = nullptr;
};
struct Layer {
  BJ47WeightsV1 weights;
  decltype(&layer_prefill) prefill;
  decltype(&layer_decode) decode;
  decltype(&layer_verify_2) verify{};
  decltype(&layer_decode_slots_v1) batch{};
  decltype(&layer_tp_rows) tensor{};
  // Zero heads denotes the non-invertible GDN convolution and recurrent state.
  unsigned kvHeads = 0;
  decltype(&layer_kv_rows_v1) pagedRows{};
  std::vector<pipeline::PagedKV> cache;
  std::vector<Buffer> k, v;
  void clear(int slot) {
    if (!cache.empty())
      cache[slot].clear();
    else {
      k[slot].clear();
      v[slot].clear();
    }
  }
  // An overlapped verifier can leave one uncommitted frame per slot.
  struct Snapshot {
    Buffer conv, ssm;
  };
  std::vector<Snapshot> snapshots;
};
class TemplateStage final : public MtpStage {
  StageConfig cfg;
  Library::Handle runtime{nullptr, dlclose};
  std::map<std::string, Library> templates;
  Library embed, head, mtp;
  Layer predictor{};
  decltype(&mtp_forward) predict{};
  decltype(&mtp_kv_rows_v1) predictPaged{};
  // Direct stage callers may evaluate the predictor on a verification frame.
  struct SlotState {
    int committed = 0;
    int verifyPos = -1, verifyRows = 0;
    int predictorPosition = 0, draftStart = -1;
    bool predictorVerify = false;
  };
  std::vector<SlotState> slotState;
  const bool kvTiming = pipeline::PagedKV::timingEnabled();
  decltype(&lm_head_normalize) normalize{};
  decltype(&lm_head_linear) project{};
  Buffer normalized, embeddings, predicted;
  decltype(&prepare_decode) ropeOne{};
  decltype(&lm_head_decode_slots_v1) batchHead{};
  int batchCapacity = 1;
  Phase pre{}, dec{};
  std::vector<std::unique_ptr<Mapping>> mappings;
  std::vector<Layer> layers;
  const float *rope = nullptr;
  const void *table = nullptr;
  size_t embeddingRowBytes = 0;
  BJ47WeightsV1 projection{};
  Buffer a, b, cosine, sine, logits;
  std::vector<int64_t> tokenStorage;
  size_t mapped = 0, stateBytes = 0;
  TensorHooks *tp;
  std::vector<Mapping *> bodyPacks;
  bool usedPrefill = false;
  bool verifyWeights;
  const bool thp;
  const int slots, verifyCapacity;
  const bool overlap;
  int activeSlot = 0;
  size_t recurrentBytes = 0, kvBytesPerToken = 0;
  uint64_t inputAlignment = 64;
  bool hybrid;

  const void *map(const WeightEntry &e, size_t count) {
    if (e.elements != count)
      throw std::runtime_error("DSO weight elements: " + e.path.string());
    mappings.push_back(std::make_unique<Mapping>(e, thp));
    if (verifyWeights && tp)
      verifyFileDigest(e.path, e.digest, "TP weight");
    if (verifyWeights && !tp &&
        contentDigest(mappings.back()->addr, e.bytes) != e.digest)
      throw std::runtime_error("weight digest: " + e.path.string());
    mapped += e.bytes;
    return mappings.back()->addr;
  }
  const void *run(void *input, int pos, bool prefill, bool needLogits,
                  int validRows, int rows, bool returnHidden = false,
                  const int *slotIds = nullptr,
                  const int *positions = nullptr) {
    auto &p = prefill ? pre : dec;

    if (!input || validRows < 1 || validRows > rows || pos < 0 ||
        (!slotIds && pos > cfg.context - rows))
      throw std::out_of_range("invalid stage input/position");
    auto checked = [&](int code, int layer, const char *operation) {
      if (code)
        throw std::runtime_error(
            std::string(operation) + (prefill ? " prefill" : " decode") +
            " layer=" + std::to_string(layer) + " pos=" + std::to_string(pos) +
            " rc=" + std::to_string(code));
    };
    BJ47FrameRowsV2 rowInfo{validRows};
    BJ47FrameV1 frame{pos, cosine.data(), sine.data(),
                      hybrid ? &rowInfo : nullptr};
    if (!prefill && rows > 1 && p.prepare) {
      int stride =
          static_cast<int>(cosine.bytes / (cfg.prefillChunk * sizeof(float)));
      for (int i = 0; i < rows; ++i)
        checked(ropeOne(rope, positions ? positions[i] : pos + i,
                        cosine.data() + i * stride, sine.data() + i * stride,
                        nullptr),
                cfg.startLayer, "prepare row");
    } else if (p.prepare)
      checked(p.prepare(rope, pos, cosine.data(), sine.data(), nullptr),
              cfg.startLayer, "prepare");
    auto in = static_cast<const float *>(input);
    float *out = a.data();
    if (p.embed || p.embedF16) {
      // Scalar decode tokens can reside on an unaligned MPI caller stack.
      void *aligned = tokenStorage.data();
      size_t space = tokenStorage.size() * sizeof(int64_t);
      auto ids = static_cast<int64_t *>(
          std::align(64, rows * sizeof(int64_t), aligned, space));
      std::copy_n(static_cast<const int64_t *>(input), rows, ids);
      int calls = prefill ? 1 : rows;
      for (int i = 0; i < calls; ++i)
        checked(p.embedF16 ? p.embedF16(static_cast<const uint16_t *>(table),
                                        ids + i, out + i * cfg.activationWidth)
                           : p.embed(static_cast<const float *>(table), ids + i,
                                     out + i * cfg.activationWidth),
                0, "embed");
      in = out;
      out = b.data();
    } else if (reinterpret_cast<uintptr_t>(in) % inputAlignment) {
      // Transport-owned receive buffers only promise float alignment.
      // Use the spare aligned buffer as input to the first local layer.
      std::copy_n(in, size_t(rows) * cfg.activationWidth, b.data());
      in = b.data();
    }
    if (tp && tp->dispatch)
      tp->dispatch(in, static_cast<const int64_t *>(input), activeSlot, pos,
                   rows, validRows);
    if (!bodyPacks.empty() && usedPrefill != prefill) {
      // Release the other packed layout's resident pages at phase boundaries.
      for (auto pack : bodyPacks)
        if (madvise(pack->addr, pack->bytes, MADV_DONTNEED))
          throw std::runtime_error("discard cold packed layout");
      usedPrefill = prefill;
    }
    uint64_t scanNanos = 0;
    size_t pageBytes = 0;
    const bool verifying = !slotIds && !prefill && rows > 1;
    auto &slot = slotState[slotIds ? slotIds[0] : activeSlot];
    if (slot.verifyPos >= 0)
      throw std::logic_error("unfinished verification for active slot");
    if (verifying) {
      slot.verifyPos = pos;
      slot.verifyRows = rows;
    }
    for (int i = cfg.startLayer; i < cfg.endLayer; ++i) {
      auto &l = layers[i - cfg.startLayer];
      auto kernel = prefill ? l.prefill : l.decode;
      BJ47VerifyRows snapshot{{rows}, nullptr, nullptr};
      if (verifying) {
        kernel = l.verify;
        if (!l.snapshots.empty()) {
          auto &saved = l.snapshots[overlap ? activeSlot : 0];
          snapshot.conv_snapshot = saved.conv.data();
          snapshot.ssm_snapshot = saved.ssm.data();
        }
        frame.aux = &snapshot;
      }
      if (slotIds) {
        BJ47DecodeSlotV1 states[4]{};
        uint64_t before = 0;
        for (int r = 0; r < rows; ++r) {
          int id = slotIds[r];
          states[r].position = positions[r];
          if (l.cache.empty()) {
            states[r].state_a = l.k[id].data();
            states[r].state_b = l.v[id].data();
          } else {
            states[r].cache = &l.cache[id];
            if (kvTiming)
              before += l.cache[id].attentionNanos();
          }
        }
        checked(l.batch(&l.weights, in, states, &frame, out, rows), i,
                "batched layer");
        if (kvTiming && !l.cache.empty()) {
          uint64_t after = 0;
          for (int r = 0; r < rows; ++r) {
            after += l.cache[slotIds[r]].attentionNanos();
            pageBytes += l.cache[slotIds[r]].bytes();
          }
          scanNanos += after - before;
        }
      } else if (l.pagedRows) {
        auto &cache = l.cache[activeSlot];
        if (verifying)
          cache.beginVerify();
        const uint64_t before = cache.attentionNanos();
        checked(l.pagedRows(&l.weights, in, &cache, &frame, out, rows,
                            tp ? tp->reduce : nullptr,
                            tp ? tp->context : nullptr),
                i, "paged attention");
        if (kvTiming) {
          scanNanos += cache.attentionNanos() - before;
          pageBytes += cache.bytes();
        }
      } else if (l.tensor)
        checked(l.tensor(&l.weights, in, l.k[activeSlot].data(),
                         l.v[activeSlot].data(), &frame, out, rows, tp->reduce,
                         tp->context),
                i, "TP layer");
      else
        checked(kernel(&l.weights, in, l.k[activeSlot].data(),
                       l.v[activeSlot].data(), &frame, out),
                i, "layer");
      in = out;
      out = (out == a.data() ? b.data() : a.data());
    }
    if (slotIds) {
      for (int r = 0; r < rows; ++r)
        slotState[slotIds[r]].committed = positions[r] + 1;
    } else if (!verifying)
      slot.committed = pos + validRows;
    if (kvTiming)
      std::fprintf(stderr,
                   "pp_kv start=%d pos=%d rows=%d phase=%s scan_ns=%llu "
                   "page_bytes=%zu vm_swap_kib=%ld\n",
                   cfg.startLayer, pos, validRows,
                   prefill ? "prefill" : "decode",
                   static_cast<unsigned long long>(scanNanos), pageBytes,
                   sampleSwapKiB());
    if (!p.head)
      return in;
    if (slotIds) {
      checked(batchHead(&projection, in, logits.data(), rows), cfg.endLayer,
              "batched head");
      return logits.data();
    }
    if (returnHidden) {
      checked(normalize(&projection, in, normalized.data(), validRows),
              cfg.endLayer, "final norm");
      return normalized.data();
    }
    if (needLogits)
      checked(p.head(&projection,
                     in + size_t(validRows - 1) * cfg.activationWidth,
                     logits.data()),
              cfg.endLayer, "head");
    return logits.data();
  }

public:
  TemplateStage(const TemplateBundle &bundle, LayerRange range, bool verify,
                int slotCount, bool enableMtp, int maxDraft, bool usePredictor,
                TensorHooks *hooks, pipeline::KvOptions kvOptions,
                int kvContext, bool mtpOverlap)
      : cfg(bundle.config), tp(hooks), verifyWeights(verify), thp(bundle.thp),
        slots(slotCount), verifyCapacity(maxDraft + 1), overlap(mtpOverlap),
        hybrid(bundle.hybrid) {
    const bool bounded = kvOptions.evict != pipeline::KvEvict::None;
    const bool needPaged =
        bounded || kvOptions.dtype != pipeline::KvDtype::F32 || kvContext != 0;
    if (!hybrid && needPaged)
      throw std::invalid_argument("KV options require a hybrid bundle");
    // Keep descriptor validation tied to the compiled manifest. The staged
    // pipeline advertises its own logical limit to the generation protocol.
    const int chunk = cfg.prefillChunk;
    const int maxContext =
        ((std::numeric_limits<int>::max() - chunk) / chunk) * chunk;
    if (kvContext &&
        (kvContext < chunk || kvContext % chunk || kvContext > maxContext))
      throw std::invalid_argument(
          "--kv-context must be a supported multiple of prefill chunk");
    if (kvContext || bounded)
      cfg.context = kvContext ? kvContext : maxContext;
    auto addCaches = [&](Layer &layer, Library &lib) {
      // Older paged DSOs interpret every non-f16 cache as f32.
      if (kvOptions.dtype == pipeline::KvDtype::Q8_0 &&
          lib.symbol<decltype(&bj47_kv_q8_0_v1)>("bj47_kv_q8_0_v1")() != 1)
        throw std::runtime_error("incompatible Q8_0 attention kernel");
      layer.cache.reserve(slots);
      for (int slot = 0; slot < slots; ++slot)
        layer.cache.emplace_back(lib.info->kv_heads, lib.info->head_dim,
                                 kvOptions);
    };
    auto checkPositionAbi = [&](Library &lib) {
      if (cfg.context > bundle.config.context &&
          lib.symbol<decltype(&bj47_kv_position_v1)>("bj47_kv_position_v1")() !=
              1)
        throw std::runtime_error("unsupported hybrid absolute position ABI");
    };
    if (maxDraft < 1 || maxDraft > 3)
      throw std::invalid_argument("invalid maximum draft length");
    if ((bundle.tpRank >= 0) != bool(tp) || (tp && !tp->reduce))
      throw std::invalid_argument("TP bundle requires a tensor collective");
    const bool endpoints = !tp || bundle.tpRank == bundle.tpHost;
    if (slots < 1)
      throw std::invalid_argument("Route B requires at least one KV slot");
    slotState.resize(slots);
    auto [start, end] = range;
    if (start < 0 || start >= end || end > cfg.totalLayers)
      throw std::invalid_argument("invalid local layer range");
    cfg.startLayer = start;
    cfg.endLayer = end;
    if (!bundle.runtimeDigest.empty()) {
      verifyFileDigest(bundle.runtime, bundle.runtimeDigest, "runtime");
      // Load the verified SONAME before opening template dependencies, even
      // when the launcher supplied additional library search paths.
      runtime.reset(dlopen(bundle.runtime.c_str(), RTLD_LOCAL | RTLD_NOW));
      if (!runtime)
        throw std::runtime_error(bundle.runtime.string() + ": " + dlerror());
    }
    auto weights = [&](const std::string &owner, int id, const Library &lib) {
      BJ47WeightsV1 w{
          static_cast<const float *>(map(bundle.weights.at({owner, id, "f32"}),
                                         lib.info->f32_elements)),
          nullptr};
      if (lib.info->i8_elements || bundle.weights.count({owner, id, "q4"}))
        w.q4 = static_cast<const int8_t *>(
            map(bundle.weights.at({owner, id, "q4"}), lib.info->i8_elements));
      return w;
    };
    if (endpoints && start == 0) {
      embed.open(bundle, "embed", 1);
      if (embed.hybrid && embed.hybrid->embed_dtype == 2) {
        table = map(bundle.weights.at({"embed", -1, "f16"}),
                    embed.hybrid->f16_elements);
        pre.embedF16 =
            embed.symbol<decltype(pre.embedF16)>("embed_prefill_f16");
        dec.embedF16 = embed.symbol<decltype(dec.embedF16)>("embed_decode_f16");
      } else {
        table = map(bundle.weights.at({"embed", -1, "f32"}),
                    embed.info->f32_elements);
        pre.embed = embed.symbol<decltype(pre.embed)>("embed_prefill");
        dec.embed = embed.symbol<decltype(dec.embed)>("embed_decode");
      }
      embeddingRowBytes = size_t(cfg.activationWidth) * (pre.embedF16 ? 2 : 4);
      tokenStorage.resize(size_t(cfg.prefillChunk) + 8);
    } else if (overlap && usePredictor && end == cfg.totalLayers) {
      // Map the table for shifted predictor inputs. The backbone on this
      // rank receives activations, so its embedding kernels stay disabled.
      const bool half = bundle.weights.count({"embed", -1, "f16"});
      embeddingRowBytes = size_t(cfg.activationWidth) * (half ? 2 : 4);
      table =
          map(bundle.weights.at({"embed", -1, half ? "f16" : "f32"}),
              product({size_t(cfg.activationWidth), size_t(cfg.vocabSize)}));
    }
    if (endpoints && end == cfg.totalLayers) {
      head.open(bundle, "lm_head", 3);
      projection = weights("head", -1, head);
      batchHead = reinterpret_cast<decltype(batchHead)>(
          dlsym(head.handle.get(), "lm_head_decode_slots_v1"));
      pre.head = head.symbol<decltype(pre.head)>("lm_head_prefill");
      dec.head = head.symbol<decltype(dec.head)>("lm_head_decode");
      logits.allocate(size_t(cfg.vocabSize) * (enableMtp ? maxDraft + 1 : 1));
      if (enableMtp) {
        normalize = head.symbol<decltype(normalize)>("lm_head_normalize");
        project = head.symbol<decltype(project)>("lm_head_linear");
      }
      if (enableMtp && usePredictor) {
        mtp.open(bundle, "mtp_layer", 6);
        predictor.kvHeads = mtp.info->kv_heads;
        predictor.weights = weights("mtp", -1, mtp);
        predict = mtp.symbol<decltype(predict)>("mtp_forward");
        predictPaged = reinterpret_cast<decltype(predictPaged)>(
            dlsym(mtp.handle.get(), "mtp_kv_rows_v1"));
        checkPositionAbi(mtp);
        if (predictPaged)
          addCaches(predictor, mtp);
        else if (needPaged)
          throw std::runtime_error("rebuild MTP kernel with mtp_kv_rows_v1");
        else {
          predictor.k.resize(slots);
          predictor.v.resize(slots);
          for (int i = 0; i < slots; ++i) {
            predictor.k[i].allocate(mtp.hybrid->state_a_elements, true);
            predictor.v[i].allocate(mtp.hybrid->state_b_elements, true);
            stateBytes += predictor.k[i].bytes + predictor.v[i].bytes;
          }
          kvBytesPerToken +=
              (predictor.k[0].bytes + predictor.v[0].bytes) / cfg.context;
        }
      }
    }
    size_t kv = product({size_t(bundle.kvHeads), size_t(bundle.headDim),
                         size_t(bundle.config.context)});
    size_t rotary = bundle.headDim;
    layers.resize(end - start);
    for (int i = start; i < end; ++i) {
      const auto &type = bundle.layerTypes[i];
      const auto role = bundle.hybrid ? type + "_layer" : type;
      auto [entry, inserted] = templates.try_emplace(role);
      auto &lib = entry->second;
      if (inserted) {
        lib.open(bundle, role, !hybrid ? 2 : type == "gdn" ? 4 : 5);
        if (hybrid)
          checkPositionAbi(lib);
        if (i == start)
          inputAlignment = lib.info->required_alignment;
        if (lib.info->rope_elements) {
          pre.prepare = lib.symbol<decltype(pre.prepare)>("prepare_prefill");
          dec.prepare = lib.symbol<decltype(dec.prepare)>("prepare_decode");
          rope = static_cast<const float *>(map(
              bundle.weights.at({"rope", -1, "f32"}), lib.info->rope_elements));
          if (lib.hybrid)
            rotary = lib.hybrid->rotary_dim;
        }
      }
      auto &l = layers[i - start];
      l.kvHeads = type == "gdn" ? 0u : lib.info->kv_heads;
      l.weights = weights(bundle.hybrid ? type : "decoder", i, lib);
      if (tp) {
        l.tensor = lib.symbol<decltype(l.tensor)>("layer_tp_rows");
        if (l.weights.q4)
          bodyPacks.push_back(mappings.back().get());
      }
      l.prefill = lib.symbol<decltype(l.prefill)>("layer_prefill");
      l.decode = lib.symbol<decltype(l.decode)>("layer_decode");
      l.batch = reinterpret_cast<decltype(l.batch)>(
          dlsym(lib.handle.get(), "layer_decode_slots_v1"));
      if (enableMtp)
        l.verify = lib.symbol<decltype(l.verify)>(
            maxDraft == 1 ? "layer_verify_2" : "layer_verify");
      if (type == "full_attn") {
        l.pagedRows = reinterpret_cast<decltype(l.pagedRows)>(
            dlsym(lib.handle.get(), "layer_kv_rows_v1"));
        if (l.pagedRows) {
          addCaches(l, lib);
          continue;
        }
        if (needPaged)
          throw std::runtime_error(
              "rebuild attention kernel with layer_kv_rows_v1");
      }
      const size_t stateA = lib.hybrid ? lib.hybrid->state_a_elements : kv;
      const size_t stateB = lib.hybrid ? lib.hybrid->state_b_elements : kv;
      if (enableMtp && type == "gdn") {
        l.snapshots.resize(overlap ? slots : 1);
        for (auto &saved : l.snapshots) {
          saved.conv.allocate(product({stateA, size_t(maxDraft)}));
          saved.ssm.allocate(product({stateB, size_t(maxDraft)}));
          stateBytes += saved.conv.bytes + saved.ssm.bytes;
        }
      }
      l.k.resize(slots);
      l.v.resize(slots);
      for (int slot = 0; slot < slots; ++slot) {
        l.k[slot].allocate(stateA, true);
        l.v[slot].allocate(stateB, true);
      }
      const auto aBytes = product({stateA, sizeof(float), size_t(slots)});
      const auto bBytes = product({stateB, sizeof(float), size_t(slots)});
      if (aBytes > SIZE_MAX - bBytes ||
          stateBytes > SIZE_MAX - (aBytes + bBytes))
        throw std::length_error("Route B state storage size overflow");
      stateBytes += aBytes + bBytes;
      const size_t layerBytes = l.k[0].bytes + l.v[0].bytes;
      if (l.kvHeads)
        kvBytesPerToken += layerBytes / cfg.context;
      else
        recurrentBytes += layerBytes;
    }
    auto hidden =
        product({size_t(cfg.prefillChunk), size_t(cfg.activationWidth)});
    if (normalize)
      normalized.allocate(hidden);
    if (predict) {
      embeddings.allocate(hidden);
      predicted.allocate(hidden);
      if (!rope) {
        rope = static_cast<const float *>(map(
            bundle.weights.at({"rope", -1, "f32"}), mtp.info->rope_elements));
        rotary = mtp.hybrid->rotary_dim;
      }
      ropeOne = mtp.symbol<decltype(ropeOne)>("prepare_decode");
    } else
      ropeOne = dec.prepare;
    a.allocate(hidden);
    b.allocate(hidden);
    if (rope) {
      auto frame = product({size_t(cfg.prefillChunk), rotary});
      cosine.allocate(frame);
      sine.allocate(frame);
    }
    if (std::getenv("BUDDY_PP_TIMING") || std::getenv("BUDDY_PP_STORAGE"))
      std::fprintf(stderr,
                   "pp_storage start=%d end=%d mapped_bytes=%zu kv_bytes=%zu\n",
                   start, end, mapped, stateBytes);
  }
  void prepareDecodeBatch(int capacity) override {
    if (capacity != 2 && capacity != 4)
      throw std::invalid_argument("batched decode capacity must be 2 or 4");
    if (capacity <= batchCapacity)
      return;
    if (!hybrid || tp || cfg.prefillChunk < capacity)
      throw std::invalid_argument("batched decode requires a hybrid PP bundle");
    if (std::any_of(layers.begin(), layers.end(),
                    [](const Layer &l) { return !l.batch; }) ||
        (dec.head && !batchHead))
      throw std::runtime_error(
          "rebuild hybrid templates for multi-slot decode");
    if (dec.head) {
      size_t elements = product({size_t(capacity), size_t(cfg.vocabSize)});
      if (elements > logits.bytes / sizeof(float))
        logits.allocate(elements);
    }
    batchCapacity = capacity;
  }
  const void *decodeBatch(void *input, const int *slotIds, const int *positions,
                          int rows) override {
    if (!input || !slotIds || !positions || rows < 2 || rows > 4)
      throw std::invalid_argument("invalid batched decode frame");
    prepareDecodeBatch(rows == 2 ? 2 : 4);
    for (int r = 0; r < rows; ++r) {
      int id = slotIds[r];
      checkSlot(id);
      if (std::find(slotIds, slotIds + r, id) != slotIds + r)
        throw std::invalid_argument("duplicate slot in batched decode");
      if (positions[r] < 0 || positions[r] >= cfg.context ||
          positions[r] != slotState[id].committed ||
          slotState[id].verifyPos >= 0 || slotState[id].draftStart >= 0)
        throw std::invalid_argument("invalid batched decode slot position");
    }
    return run(input, positions[0], false, true, rows, rows, false, slotIds,
               positions);
  }
  const StageConfig &configuration() const override { return cfg; }
  int maxSlots() const override { return slots; }
  void checkSlot(int slot) const {
    if (slot < 0 || slot >= slots)
      throw std::out_of_range("Route B KV slot");
  }
  void setActiveSlot(int slot) override {
    checkSlot(slot);
    activeSlot = slot;
  }
  void clearSlot(int slot) override {
    checkSlot(slot);
    if (tp && tp->clear)
      tp->clear(slot);
    slotState[slot] = {};
    for (auto &layer : layers)
      layer.clear(slot);
    if (predict)
      predictor.clear(slot);
  }
  const void *prefixRow(void *input, int pos, bool needLogits) override {
    return run(input, pos, false, needLogits, 1, 1);
  }
  size_t prefixSnapshotBytes(int pos) const override {
    if (pos <= 0 || pos > cfg.context)
      throw std::out_of_range("Route B prefix position");
    const size_t flat = recurrentBytes + size_t(pos) * kvBytesPerToken;
    size_t bytes = flat;
    visitStateLayers([&](const Layer &layer) {
      if (!layer.cache.empty()) {
        const size_t n = layer.cache.front().snapshotBytes(pos);
        if (n > SIZE_MAX - bytes)
          throw std::length_error("prefix checkpoint size overflow");
        bytes += n;
      }
    });
    return bytes;
  }

private:
  template <typename Visit> void visitStateLayers(Visit visit) const {
    for (const auto &layer : layers)
      visit(layer);
    if (predict)
      visit(predictor);
  }
  // Legacy flat attention can restore an arbitrary LCP. GDN and paged
  // hybrid layers restore precisely at their saved sequence boundary.
  template <typename Copy>
  void visitFlatPrefix(int slot, int stored, int matched, Copy copy) const {
    size_t packed = 0;
    visitStateLayers([&](const Layer &layer) {
      if (!layer.cache.empty())
        return;
      for (const auto *buffers : {&layer.k, &layer.v}) {
        const auto &buffer = (*buffers)[slot];
        const size_t elements = buffer.bytes / sizeof(float);
        if (!layer.kvHeads) {
          copy(buffer.data(), packed, elements);
          packed += elements;
          continue;
        }
        const size_t stride = elements / layer.kvHeads;
        const size_t dim = stride / cfg.context;
        for (unsigned h = 0; h < layer.kvHeads; ++h) {
          copy(buffer.data() + h * stride, packed, matched * dim);
          packed += stored * dim;
        }
      }
    });
  }

public:
  StagePrefixSnapshot savePrefix(int slot, int pos) const override {
    checkSlot(slot);
    const auto &state = slotState[slot];
    const size_t bytes = prefixSnapshotBytes(pos);
    if (state.verifyPos >= 0 || state.draftStart >= 0 ||
        pos > state.committed || (hybrid && pos != state.committed) ||
        (predict && state.predictorPosition != pos))
      throw std::invalid_argument("prefix is not committed at this position");
    const size_t flat = recurrentBytes + size_t(pos) * kvBytesPerToken;
    StagePrefixSnapshot snap{this, pos,
                             std::vector<float>(flat / sizeof(float)),
                             std::vector<std::byte>(bytes - flat)};
    visitFlatPrefix(
        slot, pos, pos, [&](const float *src, size_t offset, size_t n) {
          std::memcpy(snap.state.data() + offset, src, n * sizeof(float));
        });
    size_t offset = 0;
    visitStateLayers([&](const Layer &layer) {
      if (!layer.cache.empty()) {
        const auto &cache = layer.cache[slot];
        cache.writeSnapshot(snap.paged.data() + offset, pos);
        offset += cache.snapshotBytes(pos);
      }
    });
    return snap;
  }

  void restorePrefix(int slot, const StagePrefixSnapshot &snap,
                     int matched) override {
    checkSlot(slot);
    if (snap.owner != this || matched <= 0 || matched > snap.position ||
        (hybrid && matched != snap.position) ||
        slotState[slot].verifyPos >= 0 || slotState[slot].draftStart >= 0)
      throw std::invalid_argument("incompatible Route B prefix snapshot");
    const size_t bytes = prefixSnapshotBytes(snap.position);
    const size_t flat =
        recurrentBytes + size_t(snap.position) * kvBytesPerToken;
    if (snap.state.size() != flat / sizeof(float) ||
        snap.paged.size() != bytes - flat)
      throw std::invalid_argument("invalid Route B checkpoint size");

    // Validate and allocate every page on this rank before mutating the slot.
    // Independent pages keep cached snapshots and sibling slots immutable.
    std::vector<pipeline::PagedKV> restored;
    size_t offset = 0;
    visitStateLayers([&](const Layer &layer) {
      if (!layer.cache.empty()) {
        const auto &cache = layer.cache[slot];
        restored.push_back(
            cache.readSnapshot(snap.paged.data() + offset, matched));
        offset += cache.snapshotBytes(matched);
      }
    });
    size_t n = 0;
    for (auto &layer : layers)
      if (!layer.cache.empty())
        layer.cache[slot] = std::move(restored[n++]);
    if (predictPaged)
      predictor.cache[slot] = std::move(restored[n]);
    visitFlatPrefix(slot, snap.position, matched,
                    [&](float *dst, size_t offset, size_t count) {
                      std::memcpy(dst, snap.state.data() + offset,
                                  count * sizeof(float));
                    });
    slotState[slot] = {};
    slotState[slot].committed = matched;
    if (predict)
      slotState[slot].predictorPosition = matched;
  }
  const float *backbone(void *input, int pos, int rows, int valid) override {
    if ((rows < 1 || rows > verifyCapacity) && rows != cfg.prefillChunk)
      throw std::invalid_argument("invalid speculative frame capacity");
    return static_cast<const float *>(
        run(input, pos, rows == cfg.prefillChunk, false, valid, rows, true));
  }
  void commitPrefix(int pos, int kept, int rows) override {
    auto &slot = slotState[activeSlot];
    if (kept < 1 || kept > rows || rows > 4 || pos < 0 ||
        pos > cfg.context - rows ||
        (rows > 1 && (slot.verifyPos != pos || slot.verifyRows != rows)) ||
        (rows == 1 && (slot.verifyPos >= 0 || slot.committed != pos + 1)))
      throw std::invalid_argument("invalid verification commit");
    if (tp && tp->commit && rows > 1)
      tp->commit(activeSlot, pos, kept, rows);
    if (slot.predictorVerify)
      rewindPredictor(pos + kept);
    for (auto &l : layers) {
      if (l.pagedRows) {
        if (rows > 1)
          l.cache[activeSlot].commitPrefix(int64_t(pos) + kept);
        continue;
      }
      if (kept == rows)
        continue;
      auto &k = l.k[activeSlot], &v = l.v[activeSlot];
      if (!l.snapshots.empty()) {
        const auto &saved = l.snapshots[overlap ? activeSlot : 0];
        std::memcpy(k.data(),
                    saved.conv.data() + (kept - 1) * (k.bytes / sizeof(float)),
                    k.bytes);
        std::memcpy(v.data(),
                    saved.ssm.data() + (kept - 1) * (v.bytes / sizeof(float)),
                    v.bytes);
      } else {
        // KV is [head, context, dim]. Restore the unused tail as well as
        // the logical position, so a slot matches scalar decode bytewise.
        const size_t dim = k.bytes / sizeof(float) / l.kvHeads / cfg.context;
        for (unsigned h = 0; h < l.kvHeads; ++h) {
          size_t start = (size_t(h) * cfg.context + pos + kept) * dim;
          size_t length = size_t(rows - kept) * dim;
          std::fill_n(k.data() + start, length, 0.f);
          std::fill_n(v.data() + start, length, 0.f);
        }
      }
    }
    slot.committed = pos + kept;
    slot.verifyPos = -1;
    slot.verifyRows = 0;
    slot.predictorVerify = false;
  }
#ifdef BUDDY_TEST_SPECULATIVE_STATE
  void compareBackboneSlots(int first, int second) const {
    for (size_t i = 0; i < layers.size(); ++i) {
      const auto &layer = layers[i];
      if (layer.pagedRows) {
        if (!layer.cache.at(first).sameState(layer.cache.at(second)))
          throw std::runtime_error("paged cache differs at layer " +
                                   std::to_string(i));
        continue;
      }
      for (auto *buffers : {&layer.k, &layer.v}) {
        const Buffer &a = buffers->at(first), &b = buffers->at(second);
        if (std::memcmp(a.data(), b.data(), a.bytes))
          throw std::runtime_error("cache differs at layer " +
                                   std::to_string(i));
      }
    }
  }
#endif
private:
  void rewindPredictor(int pos) {
    auto &slot = slotState[activeSlot];
    if (predictPaged)
      predictor.cache[activeSlot].commitPrefix(pos);
    else if (predict) {
      for (auto *buffers : {&predictor.k, &predictor.v}) {
        auto &buf = (*buffers)[activeSlot];
        const size_t stride = buf.bytes / sizeof(float) / predictor.kvHeads;
        const size_t dim = stride / cfg.context;
        for (unsigned h = 0; h < predictor.kvHeads; ++h)
          std::fill_n(buf.data() + h * stride + pos * dim,
                      (slot.predictorPosition - pos) * dim, 0.f);
      }
    }
    slot.predictorPosition = pos;
  }

public:
  void beginPredictorDraft() override {
    auto &slot = slotState[activeSlot];
    if (slot.draftStart >= 0 || slot.verifyPos >= 0)
      throw std::logic_error("unfinished predictor transaction");
    if (predictPaged)
      predictor.cache[activeSlot].beginVerify();
    slot.draftStart = slot.predictorPosition;
  }
  void rewindPredictorDraft(int pos) override {
    auto &slot = slotState[activeSlot];
    if (slot.draftStart != pos)
      throw std::logic_error("unexpected predictor draft boundary");
    rewindPredictor(pos);
    slot.draftStart = -1;
  }
  void gatherShifted(const int64_t *ids, int rows, void *packed) override {
    if (!table)
      throw std::logic_error("predictor embedding table is unavailable");
    const size_t bytes = embeddingRowBytes;
    for (int i = 0; i < rows; ++i) {
      if (ids[i] < 0 || ids[i] >= cfg.vocabSize)
        throw std::out_of_range("MTP token");
      std::memcpy(static_cast<char *>(packed) + bytes * i,
                  static_cast<const char *>(table) + bytes * ids[i], bytes);
    }
  }
  const float *draftHidden(const void *packed, bool half, const float *hidden,
                           int pos, int rows, int valid) override {
    auto n = size_t(valid) * cfg.activationWidth;
    if (half) {
      auto src = static_cast<const uint16_t *>(packed);
      pipeline::decodeInto(src, n, embeddings.data(), n);
    } else
      std::memcpy(embeddings.data(), packed, n * sizeof(float));
    int stride = mtp.hybrid->rotary_dim;
    for (int i = 0; i < valid; ++i)
      if (ropeOne(rope, pos + i, cosine.data() + i * stride,
                  sine.data() + i * stride, nullptr))
        throw std::runtime_error("MTP rotary position");
    BJ47FrameRowsV2 aux{valid};
    BJ47FrameV1 frame{pos, cosine.data(), sine.data(), &aux};
    auto &slot = slotState[activeSlot];
    if (slot.predictorPosition != pos)
      throw std::logic_error("unexpected predictor position");
    if (slot.verifyPos == pos) {
      if (predictPaged)
        predictor.cache[activeSlot].beginVerify();
      slot.predictorVerify = true;
    }
    int rc;
    if (predictPaged) {
      auto &cache = predictor.cache[activeSlot];
      rc = predictPaged(&predictor.weights, embeddings.data(), hidden, &cache,
                        &frame, predicted.data(), rows);
    } else
      rc = predict(&predictor.weights, embeddings.data(), hidden,
                   predictor.k[activeSlot].data(),
                   predictor.v[activeSlot].data(), &frame, predicted.data(),
                   rows);
    if (rc)
      throw std::runtime_error("MTP forward");
    slot.predictorPosition = pos + valid;
    return predicted.data();
  }
  const float *linear(const float *hidden, int rows) override {
    if (!project || rows < 1 || rows > verifyCapacity ||
        project(&projection, hidden, logits.data(), rows))
      throw std::runtime_error("MTP shared head");
    return logits.data();
  }
  const uint16_t *prefill(void *) override {
    throw std::logic_error("Route B requires f32");
  }
  const uint16_t *decode(void *, int) override {
    throw std::logic_error("Route B requires f32");
  }
  const void *prefillData(void *p) override { return prefillChunk(p, 0, true); }
  const void *prefillChunk(void *p, int pos, bool head) override {
    return prefillValidRows(p, pos, head, cfg.prefillChunk);
  }
  const void *prefillValidRows(void *p, int pos, bool head, int rows) override {
    return run(p, pos, true, head, rows, cfg.prefillChunk);
  }
  const void *decodeData(void *p, int pos) override {
    return run(p, pos, false, true, 1, 1);
  }
};
} // namespace
#ifdef BUDDY_TEST_SPECULATIVE_STATE
void compareSpeculativeSlots(const MtpStage &stage, int first, int second) {
  dynamic_cast<const TemplateStage &>(stage).compareBackboneSlots(first,
                                                                  second);
}
#endif
std::unique_ptr<MtpStage>
makeTemplateStage(const TemplateBundle &b, LayerRange range, bool verify,
                  int slots, bool enableMtp, int maxDraft, bool usePredictor,
                  TensorHooks *tp, pipeline::KvOptions kv, int kvContext,
                  bool mtpOverlap) {
  return std::make_unique<TemplateStage>(b, range, verify, slots, enableMtp,
                                         maxDraft, usePredictor, tp, kv,
                                         kvContext, mtpOverlap);
}
} // namespace buddy::runtime
