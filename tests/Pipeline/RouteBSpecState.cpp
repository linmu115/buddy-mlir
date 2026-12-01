// Drive the production stage with independent slots. Compare every byte
// of all backbone caches, including unused KV tails, after each commit.
#include "PipelineGenerate.h"
#include "route_b/MtpGenerate.h"
#include <cstring>

namespace buddy::runtime {
void compareSpeculativeSlots(const MtpStage &, int, int);
}
using namespace buddy::runtime;
using namespace buddy::runtime::pipeline;

// Snapshot both speculative slots before committing either. Each has its own
// scalar reference, so a shared GDN rollback buffer corrupts the comparison
// even if the argmax happens to remain unchanged.
void checkPendingSnapshots(MtpStage &stage, mtp::Link &link) {
  const int chunk = stage.configuration().prefillChunk;
  std::array<std::array<int64_t, 4>, 2> ids{
      {{100, 101, 102, 103}, {80, 41, 42, 88}}};
  for (int slot = 0; slot < 4; ++slot) {
    int stream = slot % 2;
    std::vector<int64_t> prompt(chunk, stream == 0 ? 100 : 80);
    stage.clearSlot(slot);
    stage.setActiveSlot(slot);
    link.backbone(prompt.data(), 0, chunk, stream + 1);
  }
  for (int stream = 0; stream < 2; ++stream) {
    stage.setActiveSlot(stream);
    link.backbone(ids[stream].data(), stream + 1, 4, 4);
  }
  for (int stream = 0; stream < 2; ++stream) {
    int pos = stream + 1, kept = 2 - stream;
    stage.setActiveSlot(stream);
    stage.commitPrefix(pos, kept, 4);
    stage.setActiveSlot(stream + 2);
    for (int i = 0; i < kept; ++i)
      link.backbone(&ids[stream][i], pos + i, 1, 1);
    compareSpeculativeSlots(stage, stream, stream + 2);
  }
}

void checkShiftedRows(MtpStage &stage, const TemplateBundle &bundle) {
  const bool half = bundle.weights.count({"embed", -1, "f16"});
  const auto &weight = bundle.weights.at({"embed", -1, half ? "f16" : "f32"});
  const size_t rowBytes =
      size_t(bundle.config.activationWidth) * (half ? 2 : 4);
  std::array<int64_t, 3> ids{101, 40, 88};
  std::vector<char> packed(rowBytes * ids.size()), expected(packed.size());
  std::ifstream input(weight.path, std::ios::binary);
  for (size_t i = 0; i < ids.size(); ++i) {
    input.seekg(ids[i] * rowBytes);
    if (!input.read(expected.data() + i * rowBytes, rowBytes))
      throw std::runtime_error("could not read reference embedding row");
  }
  stage.gatherShifted(ids.data(), ids.size(), packed.data());
  if (packed != expected)
    throw std::runtime_error("shifted embedding differs from stored rows");
}

void check(const char *path, int rank, int ranks, bool halfWire,
           bool pendingOnly) {
  auto bundle = TemplateBundle::load(path);
  const int layers = bundle.config.totalLayers;
  const int cut = layers / 2;
  const LayerRange range{rank == 0 ? 0 : cut,
                         ranks == 1 || rank ? layers : cut};
  auto stage = makeTemplateStage(bundle, range, false, 4, true, 3, pendingOnly,
                                 nullptr, true);
  mtp::Link link(*stage, MPI_COMM_WORLD, rank, ranks - 1,
                 bundle.weights.count({"embed", -1, "f16"}), halfWire);
  checkPendingSnapshots(*stage, link);
  if (pendingOnly) {
    checkShiftedRows(*stage, bundle);
    std::cout
        << "rank=" << rank
        << " pending=2 backbone_state_byte_diff=0 embedding_byte_diff=0\n";
    return;
  }
  auto &cfg = stage->configuration();
  auto top = [&](const float *row) {
    int token;
    link.greedy(row, 1, &token);
    return token;
  };
  int frames = 0;
  for (int firstPrefix = 0; firstPrefix <= 3; ++firstPrefix) {
    std::vector<int64_t> history{40,  41, 42, 100, 101, 102, 103,
                                 100, 80, 40, 41,  42,  100};
    if (firstPrefix < 3)
      history[5 + firstPrefix] = 88;
    std::vector<int64_t> prompt(cfg.prefillChunk);
    std::copy(history.begin(), history.end(), prompt.begin());
    int pos = int(history.size()), current = 0;
    for (int slot = 0; slot < 2; ++slot) {
      stage->clearSlot(slot);
      stage->setActiveSlot(slot);
      auto h = link.backbone(prompt.data(), 0, cfg.prefillChunk, pos);
      current = top(h + size_t(pos - 1) * cfg.activationWidth);
    }
    history.push_back(current);
    auto lookup = mtp::lookup(history, 2, 3);
    if (lookup.count != 3)
      throw std::runtime_error("missing seeded lookup");
    int step = 0;
    while (pos + 4 <= cfg.context) {
      // First verify a genuine prompt lookup. Then alternate mixed prefixes
      // using the known 100..103 cycle of the mixed fixture.
      int k = step ? 1 + step % 3 : 3;
      int wanted = step ? (step / 3) % (k + 1) : firstPrefix;
      std::array<int64_t, 4> ids{current};
      for (int i = 0; i < k; ++i)
        ids[i + 1] =
            step ? (i == wanted ? 88 : 100 + (current - 100 + i + 1) % 4)
                 : lookup.tokens[i];
      stage->setActiveSlot(1);
      auto h = link.backbone(ids.data(), pos, k + 1, k + 1);
      mtp::Draft draft;
      draft.count = k;
      std::copy_n(ids.begin() + 1, k, draft.tokens.begin());
      const auto [accepted, correction] = link.verify(h, draft);
      if (accepted != wanted)
        throw std::runtime_error("unexpected prefix");
      const int kept = accepted + 1;
      stage->commitPrefix(pos, kept, k + 1);
      stage->setActiveSlot(0);
      for (int i = 0; i < kept; ++i) {
        auto single = link.backbone(&ids[i], pos + i, 1, 1);
        if (top(single) != (i == accepted ? correction : draft.tokens[i]))
          throw std::runtime_error("token differs");
      }
      compareSpeculativeSlots(*stage, 0, 1);
      current = correction;
      pos += kept;
      ++step;
      ++frames;
    }
    if (step < 100)
      throw std::runtime_error("short rollback trace");
  }
  std::cout << "wire=" << (halfWire ? "f16" : "f32") << " rank=" << rank
            << " frames=" << frames
            << " lookup_accept=0,1,2,3 token_diff=0 backbone_state_byte_diff=0"
            << std::endl;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    if (argc < 2 || argc > 4 || ranks > 2)
      throw std::invalid_argument("expected bundle.json [f32|f16] "
                                  "[pending-only] under one or two ranks");
    const std::string wire = argc >= 3 ? argv[2] : "f32";
    if (wire != "f32" && wire != "f16")
      throw std::invalid_argument("expected f32 or f16 wire");
    const bool pendingOnly = argc == 4;
    if (pendingOnly && std::string_view(argv[3]) != "pending-only")
      throw std::invalid_argument("unknown state probe mode");
    check(argv[1], rank, ranks, wire == "f16", pendingOnly);
  } catch (const std::exception &e) {
    std::cerr << "rank=" << rank << ' ' << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
