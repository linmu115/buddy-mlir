#include "PipelineGenerate.h"
#include "ResidentGenerate.h"
#include "TemplateBundle.h"
#include "route_b/ChatTokenizer.h"
#include "route_b/KVEvaluation.h"
#include "route_b/MtpGenerate.h"
#include "route_b/TensorParallel.h"
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <system_error>
#include <thread>

using namespace buddy::runtime;
namespace {
size_t positiveSize(const std::string &option, const std::string &value) {
  size_t result = 0;
  const auto [end, ec] =
      std::from_chars(value.data(), value.data() + value.size(), result);
  if (ec != std::errc{} || end != value.data() + value.size() || !result)
    throw std::invalid_argument(option + " expects a positive integer");
  return result;
}

struct ChatMarkers {
  int64_t start = -1, end = -1;

  explicit ChatMarkers(const std::filesystem::path &vocab) {
    // Vocab lines are the token IDs, including the bundle's added tokens.
    std::ifstream file(vocab);
    std::string token;
    for (int64_t i = 0; std::getline(file, token); ++i) {
      if (token == "<|im_start|>")
        start = i;
      else if (token == "<|im_end|>")
        end = i;
      if (start >= 0 && end >= 0)
        break;
    }
  }

  int systemBoundary(const std::string &request,
                     const std::vector<int64_t> &ids, int rows) const {
    if (start < 0 || end < 0 || rows < 2 || ids.front() != start)
      return 0;
    const auto chat = nlohmann::json::parse(request);
    const auto &messages = chat.at("messages");
    if (!messages.is_array() || messages.empty() ||
        !messages.front().is_object() ||
        messages.front().value("role", std::string{}) != "system")
      return 0;
    const auto last = ids.begin() + rows;
    // Ambiguous templates or literal ChatML markers in user content can add
    // extra turns. Only checkpoint an unambiguous rendered conversation.
    if (size_t(std::count(ids.begin(), last, start)) != messages.size() + 1 ||
        size_t(std::count(ids.begin(), last, end)) != messages.size())
      return 0;
    auto next = std::find(ids.begin() + 1, last, start);
    return std::count(ids.begin() + 1, next, end) == 1
               ? static_cast<int>(next - ids.begin())
               : 0;
  }
};

void run(int argc, char **argv, int rank, int size) {
  RunConfig cfg;
  cfg.maxNewTokens = 0;
  std::string bundle, tpBundle, evaluationPath;
  std::string tpTransport = optionalEnvString("BUDDY_TP_TRANSPORT");
  if (tpTransport.empty())
    tpTransport = "mpi";
  std::string tpIface;
  const int physicalRank = rank;
  MPI_Comm generatorComm = MPI_COMM_WORLD;
  std::vector<std::string> prompts;
  auto wire = pipeline::WireDtype::Native; // Route B computes in f32.
  auto transport = pipeline::Transport::Blocking;
  bool verify = false, serve = false, mtp = false;
  pipeline::mtp::Options spec;
  bool legacyMtp = false, explicitDepth = false, explicitMode = false;
  bool requestOverlap = false;
  bool prefixCache = false, nativeCachePrefill = false;
  std::optional<size_t> cacheMB, cacheEntries, diskMB;
  std::string cacheDir;
  bool thp = false, pinCores = false, useTcm = false;
  std::optional<unsigned> spinUs;
  constexpr size_t mib = 1024 * 1024;
  int slots = 2, kvContext = 0, decodeBatch = 1, prefillChunk = 0;
  pipeline::KvOptions kv;
  bool explicitEvict = false;
  bool launcherInput = false;
  std::optional<bool> thinking;
  std::optional<std::string> list, single;
  for (int i = 1; i < argc; ++i) {
    std::string opt = argv[i];
    if (opt == "--enable-thinking" || opt == "--no-thinking") {
      thinking = opt == "--enable-thinking";
      continue;
    }
    if (opt == "--thp" || opt == "--pin-cores" || opt == "--use-tcm") {
      if (opt == "--thp")
        thp = true;
      else if (opt == "--pin-cores")
        pinCores = true;
      else
        useTcm = true;
      continue;
    }
    if (opt == "--mtp-overlap") {
      requestOverlap = true;
      continue;
    }
    if (opt == "--prefix-cache-native-prefill") {
      nativeCachePrefill = true;
      continue;
    }
    if (opt == "--prefix-cache") {
      prefixCache = true;
      continue;
    }
    if (opt == "--mtp") {
      mtp = legacyMtp = explicitMode = true;
      spec.mode = pipeline::mtp::Mode::Mtp;
      continue;
    }
    if (opt == "--launcher-stdin") {
      launcherInput = true;
      continue;
    }
    if (opt == "--serve") {
      serve = true;
      continue;
    }
    if (opt == "--verify-weights") {
      verify = true;
      continue;
    }
    if (++i == argc)
      throw std::invalid_argument("missing value for " + opt);
    std::string val = argv[i];
    if (opt == "--spin-us") {
      unsigned duration;
      auto [end, ec] =
          std::from_chars(val.data(), val.data() + val.size(), duration);
      if (ec != std::errc{} || end != val.data() + val.size())
        throw std::invalid_argument(
            "--spin-us expects an unsigned microsecond count");
      spinUs = duration;
    } else if (opt == "--prefix-cache-dir") {
      if (val.empty())
        throw std::invalid_argument("--prefix-cache-dir requires a directory");
      cacheDir = val;
      prefixCache = true;
    } else if (opt == "--prefix-cache-disk-mb")
      diskMB = positiveSize(opt, val);
    else if (opt == "--prefix-cache-max-mb")
      cacheMB = positiveSize(opt, val);
    else if (opt == "--prefix-cache-max-entries")
      cacheEntries = positiveSize(opt, val);
    else if (opt == "--bundle")
      bundle = val;
    else if (opt == "--tp-bundle")
      tpBundle = val;
    else if (opt == "--tp-transport")
      tpTransport = val;
    else if (opt == "--tp-tcp-iface")
      tpIface = val;
    else if (opt == "--ranges")
      list = val;
    else if (opt == "--spec-mode") {
      mtp = explicitMode = true;
      legacyMtp = false;
      if (val == "mtp")
        spec.mode = pipeline::mtp::Mode::Mtp;
      else if (val == "ngram")
        spec.mode = pipeline::mtp::Mode::Ngram;
      else if (val == "dspark")
        spec.mode = pipeline::mtp::Mode::DSpark;
      else
        throw std::invalid_argument("--spec-mode expects mtp, ngram or dspark");
    } else if (opt == "--max-draft") {
      explicitDepth = mtp = true;
      auto [end, ec] =
          std::from_chars(val.data(), val.data() + val.size(), spec.maxDraft);
      if (ec != std::errc{} || end != val.data() + val.size() ||
          spec.maxDraft < 1 || spec.maxDraft > 3)
        throw std::invalid_argument("--max-draft expects 1..3");
    } else if (opt == "--dspark-tau" || opt == "--dspark-min-p") {
      size_t used = 0;
      double p = std::stod(val, &used);
      if (used != val.size() || !(p >= 0 && p <= 1))
        throw std::invalid_argument(opt + " expects a probability in [0,1]");
      (opt == "--dspark-tau" ? spec.tau : spec.minP) = p;
      mtp = true;
    } else if (opt == "--stage-range")
      single = val;
    else if (opt == "--kv-eval")
      evaluationPath = val;
    else if (opt == "--prompt")
      prompts.push_back(std::move(val));
    else if (opt == "--wire") {
      if (val == "f32")
        wire = pipeline::WireDtype::Native;
      else if (val == "f16")
        wire = pipeline::WireDtype::F16;
      else
        throw std::invalid_argument("--wire expects f32 or f16");
    } else if (opt == "--transport") {
      if (val == "blocking")
        transport = pipeline::Transport::Blocking;
      else if (val == "async")
        transport = pipeline::Transport::Async;
      else
        throw std::invalid_argument("--transport expects blocking or async");
    } else if (opt == "--kv-dtype") {
      if (val == "f32")
        kv.dtype = pipeline::KvDtype::F32;
      else if (val == "f16")
        kv.dtype = pipeline::KvDtype::F16;
      else if (val == "q8_0")
        kv.dtype = pipeline::KvDtype::Q8_0;
      else
        throw std::invalid_argument("--kv-dtype expects f32, f16 or q8_0");
    } else if (opt == "--kv-evict") {
      explicitEvict = true;
      if (val == "none")
        kv.evict = pipeline::KvEvict::None;
      else if (val == "sink")
        kv.evict = pipeline::KvEvict::Sink;
      else if (val == "h2o")
        kv.evict = pipeline::KvEvict::H2O;
      else
        throw std::invalid_argument("--kv-evict expects none, sink or h2o");
    } else if (opt == "--kv-window" || opt == "--kv-sink" ||
               opt == "--kv-context") {
      int &n = opt == "--kv-window" ? kv.window
               : opt == "--kv-sink" ? kv.sink
                                    : kvContext;
      auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), n);
      if (ec != std::errc{} || end != val.data() + val.size() ||
          n < (opt == "--kv-sink" ? 0 : 1))
        throw std::invalid_argument("invalid " + opt);
    } else if (opt == "--decode-batch") {
      if (val != "1" && val != "2" && val != "4")
        throw std::invalid_argument("--decode-batch expects 1, 2 or 4");
      decodeBatch = std::stoi(val);
    } else if (opt == "--prefill-chunk") {
      if (val != "0" && val != "256" && val != "512")
        throw std::invalid_argument("--prefill-chunk expects 0, 256 or 512");
      prefillChunk = std::stoi(val);
    } else if (opt == "--slots") {
      auto [end, ec] =
          std::from_chars(val.data(), val.data() + val.size(), slots);
      if (ec != std::errc{} || end != val.data() + val.size() || slots < 1 ||
          slots > static_cast<int>(pipeline::kMaxBatchStreams))
        throw std::invalid_argument("--slots must be in 1..8");
    } else if (opt == "--total-tokens") {
      auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(),
                                       cfg.maxNewTokens);
      if (ec != std::errc{} || end != val.data() + val.size() ||
          cfg.maxNewTokens < 0)
        throw std::invalid_argument("invalid --total-tokens");
    } else
      throw std::invalid_argument("unknown option " + opt);
  }
  if (requestOverlap && !explicitMode) {
    mtp = legacyMtp = true;
    spec.mode = pipeline::mtp::Mode::Mtp;
  }
  if ((decodeBatch > 1 || prefillChunk) && (!serve || !tpBundle.empty()))
    throw std::invalid_argument("decode batching and prefill chunking require "
                                "--serve with a PP bundle");
  if (decodeBatch > 1 && mtp)
    throw std::invalid_argument("--decode-batch > 1 requires ordinary decode");
  if (!explicitEvict && kv.window)
    kv.evict = pipeline::KvEvict::Sink;
  if ((kv.evict == pipeline::KvEvict::None && (kv.window || kv.sink)) ||
      (kv.evict != pipeline::KvEvict::None && kv.window <= kv.sink))
    throw std::invalid_argument("bounded KV requires window > sink >= 0");
  const auto kvIdentity = kv.identity(kvContext);
  if (!evaluationPath.empty()) {
    if (!prompts.empty() || serve || mtp || prefixCache || !tpBundle.empty())
      throw std::invalid_argument(
          "--kv-eval requires single-stream pipeline generation");
    prompts
        .emplace_back(); // Input IDs come from the evaluation file on rank 0.
  }
  if (serve && !prompts.empty())
    throw std::invalid_argument("--serve cannot be combined with --prompt");
  if (!serve &&
      (prompts.empty() || prompts.size() > pipeline::kMaxBatchStreams))
    throw std::invalid_argument("expected 1 to 8 --prompt arguments");
  const int streamCount = static_cast<int>(prompts.size());
  if (nativeCachePrefill && !prefixCache)
    throw std::invalid_argument(
        "--prefix-cache-native-prefill requires --prefix-cache");
  if (!prefixCache && (cacheMB || cacheEntries))
    throw std::invalid_argument("cache limits require --prefix-cache");
  if (prefixCache && !tpBundle.empty())
    throw std::invalid_argument(
        "--prefix-cache requires pipeline-parallel generation");
  if (cacheMB.value_or(0) > std::numeric_limits<size_t>::max() / mib)
    throw std::invalid_argument("--prefix-cache-max-mb is too large");
  if (diskMB && cacheDir.empty())
    throw std::invalid_argument(
        "--prefix-cache-disk-mb requires --prefix-cache-dir");
  if (diskMB.value_or(0) > std::numeric_limits<size_t>::max() / mib)
    throw std::invalid_argument("--prefix-cache-disk-mb is too large");
  const size_t diskBytes = cacheDir.empty() ? 0 : diskMB.value_or(1024) * mib;
  const size_t cacheBytes = prefixCache ? cacheMB.value_or(256) * mib : 0;
  const size_t maxEntries = prefixCache ? cacheEntries.value_or(8) : 0;
  const int slotCount = serve ? slots : (prefixCache && !mtp ? 1 : streamCount);
  const bool overlap = requestOverlap && slotCount > 1;
  if (overlap && (size != 2 || !tpBundle.empty()))
    throw std::invalid_argument("--mtp-overlap requires two PP ranks");
  if (legacyMtp && !explicitDepth)
    spec.maxDraft = 1;
  const bool predictor = spec.mode != pipeline::mtp::Mode::Ngram;
  if (launcherInput && (tpBundle.empty() || !serve))
    throw std::invalid_argument(
        "--launcher-stdin requires --tp-bundle and --serve");
  if (!tpBundle.empty() && (!bundle.empty() || list || single))
    throw std::invalid_argument("--tp-bundle owns both complete layer ranges");
  const auto tpMode = parseTpTransport(tpTransport);
  auto launch =
      nlohmann::json::array({mtp, serve, slotCount, int(wire), int(transport),
                             int(spec.mode), spec.maxDraft, spec.tau, spec.minP,
                             launcherInput, kvIdentity, overlap})
          .dump();
  // Each MPI rank loads the component runtime after parsing its own argv.
  auto setRuntimeOption = [](const char *name, const std::string &value) {
    if (setenv(name, value.c_str(), 1) != 0)
      throw std::system_error(errno, std::generic_category(), name);
  };
  if (pinCores)
    setRuntimeOption("BJ47_PIN_CORES", "1");
  if (spinUs)
    setRuntimeOption("BJ47_SPIN_US", std::to_string(*spinUs));
  if (useTcm)
    setRuntimeOption("BJ47_USE_TCM", "1");
  auto b = tpBundle.empty() ? TemplateBundle::load(bundle)
                            : TensorParallel::load(tpBundle, rank, size, launch,
                                                   MPI_COMM_WORLD, tpMode);
  b.thp = thp;
  std::unique_ptr<TensorParallel> tp;
  if (!tpBundle.empty()) {
    tp = std::make_unique<TensorParallel>(MPI_COMM_WORLD, rank, b,
                                          wire == pipeline::WireDtype::F16,
                                          tpMode, tpIface);
    if (physicalRank == b.tpHost)
      std::cerr << "tp_transport=" << tpTransport << '\n';
    rank = 0;
    size = 1;
    generatorComm = MPI_COMM_SELF;
  }
  if (nativeCachePrefill && !b.hybrid)
    throw std::invalid_argument(
        "--prefix-cache-native-prefill requires a hybrid bundle");
  if (mtp && !b.hybrid)
    throw std::invalid_argument("speculation requires a hybrid bundle");
  if (mtp && predictor && !b.hasMtp)
    throw std::invalid_argument(
        "--mtp requires a bundle with predictor weights");
  auto total = b.config.totalLayers;
  LayerRange range{0, total};
  std::string planIdentity =
      b.id + ",kv=" + kvIdentity + ",mtp=" + std::to_string(mtp) +
      ",overlap=" + std::to_string(overlap) +
      nlohmann::json({int(spec.mode), spec.maxDraft, spec.tau, spec.minP})
          .dump() +
      ",streamCount=" + std::to_string(streamCount) +
      ",serveMode=" + std::to_string(serve) +
      ",slots=" + std::to_string(slots) +
      ",decodeBatch=" + std::to_string(decodeBatch) +
      ",prefillChunk=" + std::to_string(prefillChunk) +
      ",nativeCachePrefill=" + std::to_string(nativeCachePrefill) +
      ",prefixBytes=" + std::to_string(cacheBytes) +
      ",prefixEntries=" + std::to_string(maxEntries) +
      ",prefixDiskBytes=" + std::to_string(diskBytes);
  if (list && single)
    throw std::invalid_argument("conflicting range options");
  if (list) {
    auto plan = parseRanges(*list, total, true);
    if (plan.size() != size_t(size))
      throw std::invalid_argument("--ranges count differs from MPI size");
    for (auto [a, e] : plan)
      planIdentity += "," + std::to_string(a) + ":" + std::to_string(e);
    range = plan[rank];
  } else if (single)
    range = parseRanges(*single, total, false).front();
  else if (size != 1)
    throw std::invalid_argument("multiple ranks require explicit ranges");
  b.config.startLayer = b.spec.startLayer = range.first;
  b.config.endLayer = b.spec.endLayer = range.second;
  pipeline::StageCheckOptions check;
  check.wireDtype = b.spec.wireDtype = wire;
  check.transport = b.spec.transport = transport;
  check.modelName = planIdentity;
  check.requireModelName = true;
  pipeline::checkAllStages(generatorComm, rank, size, b.config, check);
  if (rank == 0 && (!tp || physicalRank == b.tpHost))
    b.verifyVocab();
  auto stage = makeTemplateStage(
      b, range, verify, slotCount, mtp, spec.maxDraft, predictor,
      tp ? &tp->hooks : nullptr, kv, kvContext, overlap);
  if (decodeBatch > 1)
    stage->prepareDecodeBatch(decodeBatch);
  std::vector<int> pids;
  if (tp && serve) {
    pids.resize(2);
    int pid = getpid();
    mpiCheck(MPI_Allgather(&pid, 1, MPI_INT, pids.data(), 1, MPI_INT,
                           MPI_COMM_WORLD));
  }
  if (tp && physicalRank != b.tpHost) {
    std::thread relay;
    if (launcherInput && physicalRank == 0) {
      relay = std::thread([&] {
        try {
          tp->relayInput();
        } catch (const std::exception &e) {
          pipeline::detail::abortBatch(MPI_COMM_WORLD, physicalRank,
                                       "TP input relay", e.what());
        }
      });
    }
    try {
      tp->worker(*stage);
    } catch (const std::exception &e) {
      pipeline::detail::abortBatch(MPI_COMM_WORLD, physicalRank, "TP worker",
                                   e.what());
    }
    if (relay.joinable())
      relay.join();
    tp->reportMemory();
    reportPipelineMemory(physicalRank);
    return;
  }
  checkLocalConfig(b.spec, stage->configuration());
  auto opts = makeGenerateOptions(b.spec, b.vocab.string(), cfg,
                                  stage->configuration(), rank, size, bool(tp));
  opts.decodeBatch = decodeBatch;
  opts.prefillChunk = prefillChunk;
  opts.prefixCacheIdentity = planIdentity;
  if (diskBytes) {
    // Per-rank --stage-range launches need the entire partition in the key:
    // a changed upstream boundary may round activations on a different wire.
    int local[] = {range.first, range.second};
    std::vector<int> ranges(size_t(size) * 2);
    mpiCheck(MPI_Allgather(local, 2, MPI_INT, ranges.data(), 2, MPI_INT,
                           generatorComm));
    auto diskPlan =
        nlohmann::json::array({b.id, kvIdentity, int(wire), int(transport),
                               ranges, nativeCachePrefill, mtp, int(spec.mode),
                               spec.maxDraft, spec.tau, spec.minP, overlap});
    // Preserve R2's disk keys for the original scalar, unsliced schedule.
    if (decodeBatch != 1 || prefillChunk != 0) {
      diskPlan.push_back(decodeBatch);
      diskPlan.push_back(prefillChunk);
    }
    opts.prefixCacheIdentity = diskPlan.dump();
    opts.prefixCacheDir = cacheDir;
    opts.prefixCacheDiskBytes = diskBytes;
  }
  opts.prefixCacheBytes = cacheBytes;
  opts.prefixCacheEntries = maxEntries;
  opts.hybridPrefixCache = b.hybrid;
  opts.prefixCacheNativePrefill = nativeCachePrefill;
  opts.servePids = std::move(pids);
  if (launcherInput && b.tpHost != 0)
    opts.readServeLine = [&](std::string &line) {
      return tp->receiveInput(line);
    };
  if (thinking && b.tokenizerAssets.empty())
    throw std::invalid_argument("thinking requires a chat template");
  std::unique_ptr<ChatTokenizer> tokenizer;
  if (evaluationPath.empty() && rank == 0 && !b.tokenizerAssets.empty()) {
    tokenizer = std::make_unique<ChatTokenizer>(b.vocab.parent_path());
    if (prefixCache && b.hybrid) {
      opts.systemPrefixLength = [markers = ChatMarkers(b.vocab)](
                                    const std::string &request,
                                    const std::vector<int64_t> &ids, int rows) {
        return markers.systemBoundary(request, ids, rows);
      };
    }
    opts.chatEncode = [&](const std::string &text, bool structured) {
      using json = nlohmann::json;
      auto request =
          structured
              ? json::parse(text)
              : json{{"messages",
                      json::array({{{"role", "user"}, {"content", text}}})}};
      if (!request.contains("enable_thinking"))
        request["enable_thinking"] = thinking.value_or(true);
      if (!request.at("enable_thinking").is_boolean())
        throw std::invalid_argument("enable_thinking must be boolean");
      return tokenizer->encode(request);
    };
  }
  std::optional<pipeline::KvEvaluation> evaluation;
  if (!evaluationPath.empty()) {
    evaluation.emplace(evaluationPath, opts, stage->configuration(), rank,
                       generatorComm);
    opts.chatEncode = [&](const std::string &, bool) {
      return evaluation->prefix;
    };
    opts.evaluationToken = [&](const float *logits, int vocab, int step) {
      return evaluation->select(logits, vocab, step);
    };
  }
  if (mtp) {
    pipeline::mtp::generate(
        opts, *stage, generatorComm, rank, size,
        b.weights.count({"embed", -1, "f16"}), serve, prompts,
        list.value_or(single.value_or("0:" + std::to_string(total))), spec,
        overlap);
  } else if (serve || prefixCache) {
    if (!serve && rank == 0) {
      opts.readServeLine = [&, next = size_t{0}](std::string &line) mutable {
        if (next == prompts.size())
          return false;
        line = nlohmann::json{{"cmd", "submit"},
                              {"req_id", std::to_string(next)},
                              {"prompt", prompts[next]},
                              {"total_tokens", cfg.maxNewTokens}}
                   .dump();
        ++next;
        return true;
      };
    }
    pipeline::generateResident(
        opts, *stage, generatorComm, rank, size, slotCount,
        list.value_or(single.value_or("0:" + std::to_string(total))));
  } else if (streamCount == 1) {
    opts.prompt = std::move(prompts.front());
    pipeline::generateDistributed(opts, *stage, generatorComm, rank, size);
  } else {
    pipeline::generateDistributedBatch(opts, prompts, *stage, generatorComm,
                                       rank, size);
  }
  if (evaluation && rank == size - 1)
    evaluation->report();
  if (tp) {
    tp->stop();
    tp->reportMemory();
  }
  reportPipelineMemory(physicalRank);
}
} // namespace
int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout
        << "Usage: buddy-pp-route-b --bundle FILE [--prompt TEXT | --serve]\n"
           "Serve sampling: temperature, top_k, top_p, min_p, seed, "
           "json_object, json_allowed_keys\n";
    return 0;
  }
  int threading;
  int required = MPI_THREAD_FUNNELED;
  for (int i = 1; i < argc; ++i)
    if (std::string_view(argv[i]) == "--launcher-stdin")
      required = MPI_THREAD_MULTIPLE;
  MPI_Init_thread(&argc, &argv, required, &threading);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  try {
    if (threading < required)
      throw std::runtime_error("MPI lacks the requested thread support");
    run(argc, argv, rank, size);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "Route B rank %d: %s\n", rank, e.what());
    std::fflush(stderr);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  } catch (...) {
    pipeline::detail::abortBatch(MPI_COMM_WORLD, rank, "Route B",
                                 "unknown exception");
  }
  MPI_Finalize();
  return 0;
}
