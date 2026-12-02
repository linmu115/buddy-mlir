// Exercise the dynamically sized cache through the production full-attention
// entry point. The original contiguous kernel supplies an independent oracle.
#include "HybridConfig.h"
#include "Q8KV.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace buddy::runtime::pipeline;
using Row = std::array<float, width>;
using Trig = std::array<float, rotaryDim>;
const std::array<float, 24> norms{};
const BJ47WeightsV1 weights{norms.data(), nullptr};
constexpr std::array<float, rotaryDim / 2> inv{0.37f, 0.013f};

void require(bool ok, const std::string &reason) {
  if (!ok)
    throw std::runtime_error(reason);
}

Row token(int id) {
  Row x{};
  for (int i = 0; i < width; ++i)
    x[i] = std::sin(float(1 + id * (i + 1)) * 0.091f) +
           0.7f * std::cos(float(3 * id + i * (7 + id)) * 0.17f);
  return x;
}

void rotary(int pos, Trig &c, Trig &s) {
  require(!prepare_decode(inv.data(), pos, c.data(), s.data(), nullptr),
          "failed to prepare absolute RoPE position " + std::to_string(pos));
  for (int i = 0; i < rotaryDim; ++i) {
    const float angle = float(pos) * inv[i % (rotaryDim / 2)];
    require(c[i] == std::cos(angle) && s[i] == std::sin(angle),
            "wrapped RoPE phase");
  }
}

struct Dense {
  std::vector<float> k = std::vector<float>(kvHeads * context * headDim);
  std::vector<float> v = k;
  Row step(const Row &in, int physical, int pos) {
    Row out{};
    Trig c, s;
    rotary(pos, c, s);
    BJ47FrameRowsV2 aux{1};
    BJ47FrameV1 frame{physical, c.data(), s.data(), &aux};
    require(!layer_decode(&weights, in.data(), k.data(), v.data(), &frame,
                          out.data()),
            "contiguous full-attention failed");
    return out;
  }
};

using Tile = std::array<Row, chunk>;
Tile forward(PagedKV &cache, int pos, const Tile &inputs, int rows, int valid) {
  std::array<float, rotaryDim * chunk> c{}, s{};
  for (int r = 0; r < valid; ++r) {
    Trig cs, sn;
    rotary(pos + r, cs, sn);
    std::copy(cs.begin(), cs.end(), c.begin() + r * rotaryDim);
    std::copy(sn.begin(), sn.end(), s.begin() + r * rotaryDim);
  }
  BJ47FrameRowsV2 aux{valid};
  BJ47FrameV1 frame{pos, c.data(), s.data(), &aux};
  alignas(64) std::array<float, width * chunk> x{}, y{};
  for (int r = 0; r < rows; ++r)
    std::copy(inputs[r].begin(), inputs[r].end(), x.begin() + r * width);
  require(!layer_kv_rows_v1(&weights, x.data(), &cache, &frame, y.data(), rows,
                            nullptr, nullptr),
          "paged full-attention failed at " + std::to_string(pos));
  Tile out{};
  for (int r = 0; r < rows; ++r)
    std::copy_n(y.begin() + r * width, width, out[r].begin());
  for (int r = valid; r < rows; ++r)
    require(out[r] == Row{}, "padded output row has data");
  return out;
}

Row step(PagedKV &cache, int pos, const Row &in) {
  Tile inputs{};
  inputs[0] = in;
  return forward(cache, pos, inputs, 1, 1)[0];
}

std::array<float, 13> logits(const Row &row) {
  std::array<float, 13> out{};
  fixtureProject<width, 13, 7>(weights, row.data(), out.data(), 1);
  return out;
}

template <size_t N>
float maxError(const std::array<float, N> &a, const std::array<float, N> &b) {
  float max = 0;
  for (size_t i = 0; i < N; ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite element");
    max = std::max(max, std::abs(a[i] - b[i]));
  }
  return max;
}

void precision() {
  float worstLogit = 0, worstRow = 0;
  int comparisons = 0;
  std::set<int> ids;
  for (int seed : {5, 81, 173}) {
    Dense dense;
    PagedKV floats(kvHeads, headDim, {KvDtype::F32, KvEvict::None, 0, 0});
    PagedKV half(kvHeads, headDim, {KvDtype::F16, KvEvict::None, 0, 0});
    int last = seed;
    // Includes partial prefill chunks, a 256-token page transition, then
    // autoregressive steps using the predicted tiny-vocabulary token.
    for (int pos = 0; pos < 288;) {
      int rows = pos < 259 ? chunk : 1;
      int valid = rows == chunk ? std::min(rows, 259 - pos) : 1;
      Tile x{};
      for (int r = 0; r < valid; ++r)
        x[r] = token(rows == 1 ? last : (seed + 19 * (pos + r)) % 197);
      Tile f = forward(floats, pos, x, rows, valid);
      Tile h = forward(half, pos, x, rows, valid);
      require(half.bytes() * 2 == floats.bytes(), "incorrect fp16 page size");
      for (int r = 0; r < valid; ++r) {
        auto ref = dense.step(x[r], pos + r, pos + r);
        require(ref == f[r], "f32 default changed contiguous golden output");
        auto expected = logits(ref), actual = logits(h[r]);
        worstRow = std::max(worstRow, maxError(ref, h[r]));
        worstLogit = std::max(worstLogit, maxError(expected, actual));
        last = int(std::max_element(expected.begin(), expected.end()) -
                   expected.begin());
        int chosen = int(std::max_element(actual.begin(), actual.end()) -
                         actual.begin());
        require(last == chosen,
                "f16 changed argmax at " + std::to_string(pos + r));
        ids.insert(chosen);
        ++comparisons;
      }
      pos += valid;
    }
  }
  require(worstLogit > 0 && worstLogit < .01f && worstRow < .01f &&
              ids.size() >= 4,
          "f16 precision or token diversity outside acceptance bound");
  std::cout << "rows=" << comparisons << " distinct_top1=" << ids.size()
            << " max_abs_logit=" << worstLogit << " max_abs_hidden=" << worstRow
            << " top1_mismatches=0\n";
}

Tile inputAt(int pos, int rows) {
  Tile x{};
  for (int r = 0; r < rows; ++r)
    x[r] = token((31 * (pos + r) + 13) % 173);
  return x;
}

void rollback(KvOptions opts) {
  PagedKV candidate(kvHeads, headDim, opts), sequential(kvHeads, headDim, opts);
  require(candidate.pages() == 0 && candidate.bytes() == 0,
          "cache allocated before first row");
  for (int pos = 0; pos < 255; ++pos) {
    Row x = inputAt(pos, 1)[0];
    require(step(candidate, pos, x) == step(sequential, pos, x),
            "different prefix before verification");
  }
  require(candidate.pages() == 1, "first page ended too early");
  const size_t bytesPerRow =
      opts.dtype == KvDtype::Q8_0
          ? ((headDim + 31) / 32) * sizeof(Q8Block)
          : headDim * (opts.dtype == KvDtype::F16 ? 2u : 4u);
  const size_t bytesPerPage = 2u * 256u * kvHeads * bytesPerRow;
  require(candidate.bytes() == bytesPerPage, "incorrect page payload");
  candidate.beginVerify();
  Tile draft = inputAt(255, 4);
  auto trial = forward(candidate, 255, draft, 4, 4);
  require(trial[0] == step(sequential, 255, draft[0]), "kept row diverged");
  require(candidate.pages() == (opts.evict == KvEvict::None ? 2 : 1),
          "incorrect page count over a verifier frame");
  candidate.commitPrefix(256);
  require(candidate.pages() == 1 && candidate.nextPosition() == 256 &&
              candidate.sameState(sequential),
          "rollback failed to reclaim rejected page, values, or scores");
  for (int pos = 256; pos < 271; ++pos) {
    Row replacement = token(102 + pos % 9);
    require(step(candidate, pos, replacement) ==
                step(sequential, pos, replacement),
            "replacement differs after rollback");
  }
  for (int keep : {0, 2, 3, 4}) {
    int pos = int(candidate.nextPosition());
    Tile x = inputAt(pos, 4);
    candidate.beginVerify();
    auto results = forward(candidate, pos, x, 4, 4);
    for (int j = 0; j < keep; ++j)
      require(results[j] == step(sequential, pos + j, x[j]),
              "speculative row mismatch");
    candidate.commitPrefix(pos + keep);
    require(candidate.sameState(sequential), "incorrect partial commit");
  }
  candidate.clear();
  require(candidate.size() == 0 && candidate.nextPosition() == 0 &&
              candidate.pages() == 0 && candidate.bytes() == 0,
          "clear left allocated page payload or old metadata");
  PagedKV fresh(kvHeads, headDim, opts);
  require(step(candidate, 0, draft[0]) == step(fresh, 0, draft[0]),
          "slot reuse retained previous contents");
}

template <size_t N>
double cosine(const std::array<float, N> &a, const std::array<float, N> &b) {
  double product = 0, aa = 0, bb = 0;
  for (size_t j = 0; j < N; ++j) {
    product += double(a[j]) * b[j];
    aa += double(a[j]) * a[j];
    bb += double(b[j]) * b[j];
  }
  require(std::isfinite(product) && aa > 0 && bb > 0, "invalid norm");
  return product / std::sqrt(aa * bb);
}

void quantizedBlocks() {
  // The production 256-dimension head fits eight independent 34-byte blocks.
  PagedKV f32(2, 256), f16(2, 256, {KvDtype::F16});
  PagedKV q8(2, 256, {KvDtype::Q8_0});
  f32.append(0);
  f16.append(0);
  q8.append(0);
  require(q8.bytes() * 128 == f32.bytes() * 34 &&
              q8.bytes() * 64 == f16.bytes() * 34,
          "unexpected 256-wide Q8_0 page footprint");

  // Deliberately use different magnitudes, an all-zero block, and a tail.
  std::array<float, 99> src{}, decoded{}, query{};
  std::array<Q8Block, 4> blocks;
  for (size_t i = 0; i < src.size(); ++i) {
    const float amplitude[] = {0.f, 0.002f, 40.f, 2.f};
    src[i] = amplitude[i / 32] * std::cos(float(i) * 0.43f);
    query[i] = std::sin(float(i) * 0.31f);
  }
  quantizeQ8(blocks.data(), src.data(), src.size());
  require(blocks[0].scale == 0 && blocks[1].scale < blocks[2].scale &&
              std::all_of(
                  blocks[3].values + 3, blocks[3].values + 32,
                  [](int8_t x) { return x == 0; }),
          "Q8_0 scale or tail padding");
  const Q8Block *row = blocks.data();
  const float p = 1.f;
  accumulateQ8(decoded.data(), &row, &p, 1, src.size());
  float expectedDot = 0.f;
  for (size_t i = 0; i < src.size(); ++i) {
    const float scale =
        buddy::kvcache::detail::halfToFloat(blocks[i / 32].scale);
    require(std::abs(decoded[i] - src[i]) <= 0.51f * scale,
            "Q8_0 block quantization error");
    expectedDot += query[i] * decoded[i];
  }
  require(std::abs(dotQ8(query.data(), row, src.size()) - expectedDot) <
                  1.e-4f &&
              cosine(src, decoded) > 0.999,
          "multi-block dot or cosine");
  // Verify grouped 3-head Q8_0 kernels on both non-multiple-of-32 (99) and
  // full 256-dim (8-block) vectors.
  {
    std::array<float, 99> q1{}, q2{};
    for (size_t i = 0; i < q1.size(); ++i) {
      q1[i] = std::cos(float(i) * 0.27f);
      q2[i] = std::sin(float(i) * 0.53f + 0.4f);
    }
    float g0 = 0.f, g1 = 0.f, g2 = 0.f;
    dotQ8Group3(query.data(), q1.data(), q2.data(), row, src.size(), g0, g1, g2);
    require(std::abs(g0 - dotQ8(query.data(), row, src.size())) < 1.e-4f &&
                std::abs(g1 - dotQ8(q1.data(), row, src.size())) < 1.e-4f &&
                std::abs(g2 - dotQ8(q2.data(), row, src.size())) < 1.e-4f,
            "dotQ8Group3 99-dim mismatch");
    std::array<float, 99> o0{}, o1{}, o2{}, r1{}, r2{};
    const float p0v = 0.7f, p1v = 0.2f, p2v = 0.1f;
    accumulateQ8Group3(o0.data(), o1.data(), o2.data(), &row, &p0v, &p1v, &p2v,
                       1, src.size());
    accumulateQ8(r1.data(), &row, &p1v, 1, src.size());
    accumulateQ8(r2.data(), &row, &p2v, 1, src.size());
    for (size_t i = 0; i < src.size(); ++i)
      require(std::abs(o0[i] - p0v * decoded[i]) < 1.e-4f &&
                  std::abs(o1[i] - r1[i]) < 1.e-4f &&
                  std::abs(o2[i] - r2[i]) < 1.e-4f,
              "accumulateQ8Group3 99-dim mismatch");
  }
  {
    std::array<float, 256> sA{}, sB{}, qa{}, qb{}, qc{};
    std::array<Q8Block, 8> bA{}, bB{};
    for (size_t i = 0; i < 256; ++i) {
      sA[i] = (1.f + float(i / 32) * 0.7f) * std::cos(float(i) * 0.19f);
      sB[i] = (0.5f + float(i / 32) * 0.4f) * std::sin(float(i) * 0.23f);
      qa[i] = std::sin(float(i) * 0.17f);
      qb[i] = std::cos(float(i) * 0.29f);
      qc[i] = std::sin(float(i) * 0.41f - 0.3f);
    }
    quantizeQ8(bA.data(), sA.data(), 256);
    quantizeQ8(bB.data(), sB.data(), 256);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f;
    dotQ8Group3(qa.data(), qb.data(), qc.data(), bA.data(), 256, d0, d1, d2);
    require(std::abs(d0 - dotQ8(qa.data(), bA.data(), 256)) < 1.e-3f &&
                std::abs(d1 - dotQ8(qb.data(), bA.data(), 256)) < 1.e-3f &&
                std::abs(d2 - dotQ8(qc.data(), bA.data(), 256)) < 1.e-3f,
            "dotQ8Group3 256-dim mismatch");
    const Q8Block *rows[2] = {bA.data(), bB.data()};
    const float pa[2] = {0.35f, 0.65f}, pb[2] = {0.0f, 1.0f},
                pc[2] = {0.8f, 0.2f};
    std::array<float, 256> oa{}, ob{}, oc{}, ra{}, rb{}, rc{};
    accumulateQ8Group3(oa.data(), ob.data(), oc.data(), rows, pa, pb, pc, 2,
                       256);
    accumulateQ8(ra.data(), rows, pa, 2, 256);
    accumulateQ8(rb.data(), rows, pb, 2, 256);
    accumulateQ8(rc.data(), rows, pc, 2, 256);
    for (size_t i = 0; i < 256; ++i)
      require(std::abs(oa[i] - ra[i]) < 1.e-4f &&
                  std::abs(ob[i] - rb[i]) < 1.e-4f &&
                  std::abs(oc[i] - rc[i]) < 1.e-4f,
              "accumulateQ8Group3 256-dim mismatch");
  }
  std::cout << "q8_page_bytes=" << q8.bytes()
            << " f16_page_bytes=" << f16.bytes()
            << " f32_page_bytes=" << f32.bytes()
            << " block_cosine=" << cosine(src, decoded) << '\n';
}

void quantized() {
  quantizedBlocks();
  double worst = 1;
  int generationRows = 0, promptRows = 0, promptDifferences = 0;
  for (int seed : {5, 81, 173}) {
    PagedKV baseline(kvHeads, headDim),
        quant(kvHeads, headDim, {KvDtype::Q8_0});
    int last = seed;
    for (int pos = 0; pos < 288;) {
      const bool generating = pos >= 259;
      const int rows = generating ? 1 : chunk;
      const int valid = generating ? 1 : std::min(chunk, 259 - pos);
      Tile inputs{};
      for (int r = 0; r < valid; ++r)
        inputs[r] = token(generating ? last : (seed + 19 * (pos + r)) % 197);
      auto exact = forward(baseline, pos, inputs, rows, valid);
      auto actual = forward(quant, pos, inputs, rows, valid);
      for (int r = 0; r < valid; ++r) {
        auto refLogits = logits(exact[r]), qLogits = logits(actual[r]);
        worst = std::min(
            {worst, cosine(exact[r], actual[r]), cosine(refLogits, qLogits)});
        last = int(std::max_element(refLogits.begin(), refLogits.end()) -
                   refLogits.begin());
        int picked = int(std::max_element(qLogits.begin(), qLogits.end()) -
                         qLogits.begin());
        if (generating || pos + r == 258) {
          require(last == picked, "Q8_0 greedy continuation mismatch");
          ++generationRows;
        } else {
          promptDifferences += (last != picked);
          ++promptRows;
        }
      }
      pos += valid;
    }
  }
  require(worst > 0.999, "Q8_0 hidden/logit cosine below 0.999");
  require(promptDifferences == 0, "Q8_0 changed a fixture prefill argmax");
  for (const auto &options :
       {KvOptions{KvDtype::Q8_0}, KvOptions{KvDtype::Q8_0, KvEvict::Sink, 8, 2},
        KvOptions{KvDtype::Q8_0, KvEvict::H2O, 8, 2}}) {
    rollback(options);
    PagedKV cache(kvHeads, headDim, options);
    for (int pos = 0; pos < 261; ++pos)
      step(cache, pos, token(pos % 31));
    std::vector<std::byte> bytes(cache.snapshotBytes(261));
    cache.writeSnapshot(bytes.data(), 261);
    auto copy = cache.readSnapshot(bytes.data(), 261);
    require(cache.sameState(copy) &&
                step(cache, 261, token(93)) == step(copy, 261, token(93)),
            "Q8_0 checkpoint changed state or continuation");
    for (auto otherType : {KvDtype::F16, KvDtype::F32}) {
      auto other = options;
      other.dtype = otherType;
      PagedKV incompatible(kvHeads, headDim, other);
      bool rejected = false;
      try {
        incompatible.readSnapshot(bytes.data(), 261);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "Q8_0 checkpoint accepted as a different dtype");
    }
  }
  std::cout << std::setprecision(10) << "min_hidden_or_logit_cosine=" << worst
            << " greedy_matches=" << generationRows
            << " prefill_rows=" << promptRows
            << " prefill_argmax_differences=" << promptDifferences << '\n';
}

void pages() {
  for (auto dt : {KvDtype::F32, KvDtype::F16}) {
    rollback({dt, KvEvict::None, 0, 0});
    rollback({dt, KvEvict::Sink, 8, 2});
    rollback({dt, KvEvict::H2O, 8, 2});
  }
  PagedKV full(kvHeads, headDim, {KvDtype::F16, KvEvict::None, 0, 0});
  for (int pos = 0; pos < 16384; ++pos) {
    full.append(pos);
    require(full.pages() == size_t(1 + pos / 256),
            "page growth skipped boundary");
  }
  full.commitPrefix(512);
  require(full.pages() == 2 && full.size() == 512, "16K truncation");
  full.commitPrefix(0);
  require(full.pages() == 0 && full.size() == 0, "truncate to empty");
}

// The reference gathers retained rows from their absolute-position archive
// into a contiguous dense prefix. Score only that prefix, retaining the RoPE
// phase at which each K was produced. Each KV head has its own middle set.
struct Entry {
  int pos;
  float importance = 0;
  std::array<float, headDim> k{}, v{};
};

Row normalized(Row sample) {
  float ss = 0;
  for (float v : sample)
    ss += v * v;
  float factor = 1.f / std::sqrt(ss / width + normEpsilon);
  for (float &v : sample)
    v *= factor;
  return sample;
}

void updateScores(std::vector<Entry> &seen, int kv, const Row &input,
                  const Trig &c, const Trig &s) {
  Row x = normalized(input);
  std::array<float, attentionHeads * 2 * headDim> queries;
  proj_qProj(weights, x.data(), queries.data(), 1);
  for (int h = 0; h < attentionHeads / kvHeads; ++h) {
    float *q =
        queries.data() + (kv * (attentionHeads / kvHeads) + h) * 2 * headDim;
    float ss = 0;
    for (int j = 0; j < headDim; ++j)
      ss += q[j] * q[j];
    float scale = 1.f / std::sqrt(ss / headDim + normEpsilon);
    for (int j = 0; j < headDim; ++j)
      q[j] *= scale;
    for (int j = 0; j < rotaryDim / 2; ++j) {
      float l = q[j], r = q[j + rotaryDim / 2];
      q[j] = l * c[j] - r * s[j];
      q[j + rotaryDim / 2] = r * c[j] + l * s[j];
    }
    std::vector<double> scores;
    for (const auto &entry : seen) {
      double dot = 0;
      for (int j = 0; j < headDim; ++j)
        dot += double(q[j]) * entry.k[j];
      scores.push_back(dot / std::sqrt(double(headDim)));
    }
    double peak = *std::max_element(scores.begin(), scores.end()), total = 0;
    for (double &v : scores)
      total += (v = std::exp(v - peak));
    for (size_t i = 0; i < seen.size(); ++i)
      seen[i].importance += float(scores[i] / total);
  }
}

void sparse(KvEvict evict) {
  constexpr int sink = 2, window = 9, recent = 4;
  PagedKV actual(kvHeads, headDim, {KvDtype::F32, evict, window, sink});
  std::array<std::vector<Entry>, kvHeads> history;
  Dense dense;
  bool sawHeavyBeatOlder = false, sawDifferentHeads = false;
  for (int start = 0; start < 2 * context + 19;) {
    const int rows = start < context + 13 ? chunk : 1;
    const int valid = rows == chunk ? std::min(rows, context + 13 - start) : 1;
    auto inputs = inputAt(start, valid);
    auto outputs = forward(actual, start, inputs, rows, valid);
    for (int r = 0; r < valid; ++r) {
      int pos = start + r;
      for (auto &seen : history) {
        if (int(seen.size()) == window) {
          auto victim = seen.begin() + sink;
          if (evict == KvEvict::H2O) {
            // The incoming position occupies one of the recent entries.
            victim = std::min_element(victim, seen.end() - (recent - 1),
                                      [](const Entry &a, const Entry &b) {
                                        return a.importance < b.importance;
                                      });
            sawHeavyBeatOlder |= victim != seen.begin() + sink;
          }
          seen.erase(victim);
        }
        seen.push_back(Entry{pos});
      }
      const int last = int(history[0].size()) - 1;
      for (int h = 0; h < kvHeads; ++h)
        for (int i = 0; i < last; ++i) {
          size_t off = (h * context + i) * headDim;
          auto &entry = history[h][i];
          std::copy(entry.k.begin(), entry.k.end(), dense.k.begin() + off);
          std::copy(entry.v.begin(), entry.v.end(), dense.v.begin() + off);
        }
      auto expected = dense.step(inputs[r], last, pos);
      require(
          outputs[r] == expected,
          "sparse attention differs from dense absolute-position gather at " +
              std::to_string(pos));
      Trig c, s;
      rotary(pos, c, s);
      for (int h = 0; h < kvHeads; ++h) {
        size_t off = (h * context + last) * headDim;
        std::copy_n(dense.k.begin() + off, headDim,
                    history[h].back().k.begin());
        std::copy_n(dense.v.begin() + off, headDim,
                    history[h].back().v.begin());
        if (evict == KvEvict::H2O)
          updateScores(history[h], h, inputs[r], c, s);
        for (int i = 0; i <= last; ++i) {
          sawDifferentHeads |= history[0][i].pos != history[h][i].pos;
          if (r + 1 != valid)
            continue;
          require(actual.position(h, i) == history[h][i].pos,
                  "wrong sink, recent, or heavy position");
          if (evict == KvEvict::H2O) {
            float expectedScore = history[h][i].importance;
            require(std::abs(actual.score(h, i) - expectedScore) <
                        1.e-5f * (1 + expectedScore),
                    "incorrect normalized weight sum across grouped queries");
          }
        }
      }
      require(actual.pages() == 1 && actual.size() <= window,
              "bounded cache grew with absolute position");
    }
    start += valid;
  }
  if (evict == KvEvict::H2O)
    require(sawHeavyBeatOlder && sawDifferentHeads,
            "fixture did not distinguish heavy hitters across KV heads");
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string test = argc == 2 ? argv[1] : "";
    if (test == "precision")
      precision();
    else if (test == "q8_0")
      quantized();
    else if (test == "pages")
      pages();
    else if (test == "sink")
      sparse(KvEvict::Sink);
    else if (test == "h2o")
      sparse(KvEvict::H2O);
    else
      throw std::runtime_error("expected precision, q8_0, pages, sink or h2o");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
