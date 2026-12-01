// Two real MPI ranks running the synchronous and overlapped MTP schedulers.
// A deterministic stage exposes every tentative backbone row on both ranks.
#include "PipelineGenerate.h"
#include "route_b/MtpGenerate.h"
#include <future>
#include <sstream>

using namespace buddy::runtime;
using namespace buddy::runtime::pipeline;
using Json = nlohmann::json;

namespace {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

class TestStage final : public MtpStage {
  int rank, active = 0;
  bool halfEmbed;
  MPI_Comm crossover;
  StageConfig cfg;
  std::vector<std::vector<int>> caches;
  std::vector<float> output, predicted, projection, embeddings;

public:
  bool crossed = false;
  std::vector<std::pair<int, int>> calls;
  TestStage(int rank, int slots, bool halfEmbed, MPI_Comm crossover,
            int context = 80)
      : rank(rank), halfEmbed(halfEmbed), crossover(crossover),
        cfg{rank, rank + 1, 2, context, 2048, 64, 24, ActivationType::F32, 8},
        caches(slots), output(cfg.prefillChunk * cfg.activationWidth),
        predicted(output.size()), projection(cfg.prefillChunk * cfg.vocabSize),
        embeddings(output.size()) {}

  const StageConfig &configuration() const override { return cfg; }
  int maxSlots() const override { return static_cast<int>(caches.size()); }
  void clearSlot(int slot) override { caches.at(slot).clear(); }
  void setActiveSlot(int slot) override { active = slot; }
  const std::vector<int> &cache(int slot) const { return caches.at(slot); }

  const float *backbone(void *input, int pos, int rows, int valid) override {
    calls.emplace_back(active, pos);
    auto &cache = caches.at(active);
    require(pos == static_cast<int>(cache.size()), "wrong slot cache position");
    if (crossover != MPI_COMM_NULL && !crossed && rows < cfg.prefillChunk &&
        active == 1 - rank) {
      // Rank 1 cannot leave A's first verify until rank 0 enters B's first
      // verify. A serialized implementation times out even on an idle host.
      mpiCheck(MPI_Barrier(crossover));
      crossed = true;
    }
    std::fill(output.begin(), output.end(), -1.f);
    for (int i = 0; i < valid; ++i) {
      int off = i * cfg.activationWidth;
      auto frame = static_cast<const float *>(input);
      int token =
          rank ? int(frame[off]) : int(static_cast<int64_t *>(input)[i]);
      cache.push_back(token);
      int base = (cache.front() / 10) * 10;
      // Exactly representable in FP16. Check the full activation, including
      // its tail, to catch scratch reuse above MPI's eager size threshold.
      float stamp = float(10 * ((pos + i) % 128) + base + token);
      if (!rank) {
        std::fill_n(output.data() + off, cfg.activationWidth, stamp);
        output[off] = float(token);
      } else {
        require(std::all_of(frame + off + 1, frame + off + cfg.activationWidth,
                            [stamp](float v) { return v == stamp; }),
                "corrupt activation or stale slot state");
        output[off] = float(base + (pos + i + 1) % 5);
        output[off + 1] = float(base);
      }
    }
    return output.data();
  }

  void commitPrefix(int pos, int kept, int rows) override {
    auto &cache = caches.at(active);
    require(pos + rows == static_cast<int>(cache.size()) && kept >= 1 &&
                kept <= rows,
            "commit targets a different verify");
    cache.resize(pos + kept);
  }

  void gatherShifted(const int64_t *ids, int rows, void *packed) override {
    for (int i = 0; i < rows; ++i)
      std::fill_n(embeddings.data() + i * cfg.activationWidth,
                  cfg.activationWidth, float(ids[i]));
    size_t size = size_t(rows) * cfg.activationWidth;
    if (halfEmbed)
      encodeInto(embeddings.data(), size, static_cast<uint16_t *>(packed),
                 size);
    else
      std::memcpy(packed, embeddings.data(), size * sizeof(float));
  }

  const float *draftHidden(const void *packed, bool half, const float *hidden,
                           int pos, int, int valid) override {
    size_t size = size_t(valid) * cfg.activationWidth;
    if (half)
      decodeInto(static_cast<const uint16_t *>(packed), size, embeddings.data(),
                 size);
    else
      std::memcpy(embeddings.data(), packed, size * sizeof(float));
    for (int i = 0; i < valid; ++i) {
      int off = i * cfg.activationWidth;
      int base = int(hidden[off + 1]);
      int shifted = int(embeddings[off]);
      require(base == (caches.at(active).front() / 10) * 10 &&
                  shifted >= base && shifted < base + 5,
              "predictor input from another slot");
      // Every seventh position deliberately predicts the wrong next token.
      int delta = (pos + i) % 7 == 0 ? 2 : 1;
      predicted[off] = float(base + (shifted - base + delta) % 5);
      predicted[off + 1] = float(base);
    }
    return predicted.data();
  }

  const float *linear(const float *hidden, int rows) override {
    std::fill(projection.begin(), projection.end(), 0.f);
    for (int i = 0; i < rows; ++i) {
      int token = int(hidden[i * cfg.activationWidth]);
      require(token >= 0 && token < cfg.vocabSize, "invalid winning logit");
      projection[i * cfg.vocabSize + token] = 12.f;
    }
    return projection.data();
  }
  const uint16_t *prefill(void *) override {
    throw std::logic_error("prefill");
  }
  const uint16_t *decode(void *, int) override {
    throw std::logic_error("decode");
  }
};

std::vector<int64_t> encode(const std::string &prompt, bool) {
  if (prompt == "A") // EOS 24 is the second accepted draft on the first verify.
    return {20, 21};
  if (prompt == "C") // EOS on prefill after a slot is reused.
    return {20, 21, 22, 23};
  require(prompt == "B", "unexpected prompt");
  return std::vector<int64_t>(11, 30); // multi-chunk prefill, length completion
}

std::string generate(int rank, TestStage &stage, bool halfEmbed,
                     const std::vector<std::string> &prompts,
                     DistributedGenerateOptions opts, const mtp::Options &mode,
                     bool overlap, bool serve = false) {
  std::ostringstream captured;
  auto *original = std::cout.rdbuf(captured.rdbuf());
  try {
    mtp::generate(opts, stage, MPI_COMM_WORLD, rank, 2, halfEmbed, serve,
                  prompts, "0:1,1:2", mode, overlap);
  } catch (...) {
    std::cout.rdbuf(original);
    throw;
  }
  std::cout.rdbuf(original);
  return captured.str();
}

void check(int rank, bool halfWire, bool halfEmbed, mtp::Options mode,
           MPI_Comm crossover) {
  DistributedGenerateOptions opts;
  opts.chatEncode = encode;
  opts.tokenLimitMode = TokenLimitMode::NewTokens;
  opts.maxTokens = 42;
  opts.wireDtype = halfWire ? WireDtype::F16 : WireDtype::Native;
  std::vector<std::string> prompts{"A", "B"};
  std::vector<Json> refs;
  std::vector<std::vector<int>> caches;
  for (const auto &p : prompts) {
    TestStage reference(rank, 1, halfEmbed, MPI_COMM_NULL);
    auto out = generate(rank, reference, halfEmbed, {p}, opts, mode, false);
    if (!rank)
      refs.push_back(Json::parse(out));
    caches.push_back(reference.cache(0));
  }

  TestStage concurrent(rank, 2, halfEmbed, crossover);
  auto batch = generate(rank, concurrent, halfEmbed, prompts, opts, mode, true);
  require(concurrent.crossed, "missing cross-slot verify");
  for (int i = 0; i < 2; ++i)
    require(concurrent.cache(i) == caches[i], "committed backbone rows differ");
  if (!rank) {
    require(Json::parse(batch).at("streams") == refs,
            "token IDs or acceptance statistics differ from single-slot");
    require(refs[0]["token_ids"] == std::vector<int>{22, 23, 24},
            "EOS inside verify not exercised");
    require(refs[1]["token_ids"].size() == 42, "long slot stopped early");
    if (mode.mode == mtp::Mode::Mtp) {
      for (int prefix = 0; prefix <= mode.maxDraft; ++prefix)
        require(refs[1]["accepted_prefix_histogram"][prefix].get<int>() > 0,
                "missing accepted prefix length");
    } else
      require(refs[1]["ngram_steps"].get<int>() > 0, "DSpark lookup not used");
  }

  TestStage resident(rank, 2, halfEmbed, MPI_COMM_NULL);
  std::vector<std::string> commands;
  for (const auto &id : {"A", "B", "C"})
    commands.push_back(Json{{"cmd", "submit"},
                            {"req_id", id},
                            {"prompt", id},
                            {"max_new_tokens", id == std::string("B") ? 42 : 9}}
                           .dump());
  commands.push_back(R"({"cmd":"shutdown"})");
  size_t next = 0;
  // Schedule the same initial queue regardless of reader-thread start time.
  std::promise<void> submitted;
  auto ready = submitted.get_future();
  opts.chatEncode = [&](const std::string &p, bool structured) {
    ready.wait();
    return encode(p, structured);
  };
  opts.readServeLine = [&](std::string &line) {
    if (next == commands.size())
      return false;
    line = commands[next++];
    if (next == commands.size())
      submitted.set_value();
    return true;
  };
  auto events = generate(rank, resident, halfEmbed, {}, opts, mode, true, true);
  if (!rank) {
    std::istringstream stream(events);
    std::map<std::string, int> slots;
    std::map<std::string, std::vector<int>> tokens;
    std::vector<std::string> finished;
    for (std::string line; std::getline(stream, line);) {
      auto event = Json::parse(line);
      std::string id = event.value("req_id", std::string{});
      if (event["event"] == "accepted")
        slots[id] = event.at("slot");
      else if (event["event"] == "token") {
        require(event.at("step") == tokens[id].size(), "token step ordering");
        tokens[id].push_back(event.at("token_id"));
      } else if (event["event"] == "done") {
        require(event.at("reason") == (id == "B" ? "length" : "eos"),
                "incorrect termination reason");
        finished.push_back(id);
      } else
        require(event["event"] == "ready", "unexpected service event");
    }
    require(slots.size() == 3 && slots["A"] != slots["B"] &&
                slots["A"] == slots["C"],
            "resident slot reuse");
    require(finished.size() == 3 && finished.back() == "B",
            "resident did not drain active requests before shutdown");
    require(tokens["A"] == refs[0]["token_ids"] &&
                tokens["B"] == refs[1]["token_ids"] &&
                tokens["C"] == std::vector<int>{24},
            "resident token parity");
  }
}

void checkChunkedPrefill(int rank, bool halfWire) {
  DistributedGenerateOptions opts;
  opts.chatEncode = [](const std::string &p, bool structured) {
    return p == "long" ? std::vector<int64_t>(273, 40) : encode(p, structured);
  };
  opts.tokenLimitMode = TokenLimitMode::NewTokens;
  opts.maxTokens = 12;
  opts.wireDtype = halfWire ? WireDtype::F16 : WireDtype::Native;
  mtp::Options mode;
  mode.mode = mtp::Mode::Mtp;
  mode.maxDraft = 2;
  const std::vector<std::string> prompts{"B", "long"};
  TestStage reference(rank, 2, false, MPI_COMM_NULL, 320);
  auto expected = generate(rank, reference, false, prompts, opts, mode, false);
  opts.prefillChunk = 256;
  for (bool overlap : {false, true}) {
    TestStage stage(rank, 2, false, MPI_COMM_NULL, 320);
    auto actual = generate(rank, stage, false, prompts, opts, mode, overlap);
    const auto resume = std::find(stage.calls.begin(), stage.calls.end(),
                                  std::make_pair(1, 256));
    const auto begin =
        std::find(stage.calls.begin(), resume, std::make_pair(1, 0));
    require(resume != stage.calls.end() &&
                std::find(begin, resume, std::make_pair(0, 11)) != resume,
            "MTP did not verify the active slot between prompt slices");
    require(stage.cache(0) == reference.cache(0) &&
                stage.cache(1) == reference.cache(1),
            "chunked MTP committed rows differ");
    if (!rank)
      require(Json::parse(actual) == Json::parse(expected),
              "chunked MTP tokens or acceptance counters differ");
  }
}
} // namespace

int main(int argc, char **argv) {
  int threading;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &threading);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    require(threading >= MPI_THREAD_FUNNELED, "MPI_THREAD_FUNNELED required");
    require(ranks == 2 && argc == 2, "expected two ranks and f16/f32");
    std::string wire(argv[1]);
    require(wire == "f16" || wire == "f32", "unknown wire");
    MPI_Comm crossover;
    mpiCheck(MPI_Comm_dup(MPI_COMM_WORLD, &crossover));
    for (auto [mode, depth] :
         {std::make_pair(mtp::Mode::Mtp, 1), std::make_pair(mtp::Mode::Mtp, 2),
          std::make_pair(mtp::Mode::DSpark, 3)}) {
      mtp::Options opt;
      opt.mode = mode;
      opt.maxDraft = depth;
      for (bool halfEmbed : {false, true})
        check(rank, wire == "f16", halfEmbed, opt, crossover);
      if (!rank)
        std::cout << "wire=" << wire << " depth=" << depth
                  << " both_slot_token_diff=0 verify_crossover=1\n";
    }
    checkChunkedPrefill(rank, wire == "f16");
    mpiCheck(MPI_Comm_free(&crossover));
  } catch (const std::exception &e) {
    std::cerr << "rank " << rank << ": " << e.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
