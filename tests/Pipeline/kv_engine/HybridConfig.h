// Tiny deterministic full-attention specialization for the native KV tests.
// These projections replace the generated MLIR entry points. KV management,
// RoPE, attention, residuals, and feed-forward run through HybridKernel.cpp.
#pragma once
#include "buddy/runtime/pipeline/RouteB.h"
#include <algorithm>
#include <cmath>

#ifndef HYBRID_ROLE
#define HYBRID_ROLE 5
#endif
constexpr int vocab = 248080;
constexpr int context = 512, chunk = 64, width = 8, intermediate = 8;
constexpr int attentionHeads = 4, kvHeads = 2, headDim = 4, rotaryDim = 4;
constexpr int qNorm = 0, kNorm = 4, inputNorm = 8, postNorm = 16;
constexpr float normEpsilon = 1.e-6f;
constexpr int finalNorm = 0;
constexpr bool attentionRole = HYBRID_ROLE == 5 || HYBRID_ROLE == 6;
constexpr int fixtureRope = attentionRole ? rotaryDim : 0;
constexpr int stateElements = attentionRole ? kvHeads * context * headDim : 0;
constexpr int weightElements = HYBRID_ROLE == 1   ? (vocab * width)
                               : HYBRID_ROLE == 3 ? width
                                                  : 24;
constexpr BJ47KernelInfoV2 kernelInfo{{2,
                                       sizeof(BJ47KernelInfoV2),
                                       HYBRID_ROLE,
                                       chunk,
                                       context,
                                       width,
                                       kvHeads,
                                       headDim,
                                       vocab,
                                       weightElements,
                                       0,
                                       fixtureRope / 2,
                                       0,
                                       0,
                                       64,
                                       {},
                                       {}},
                                      stateElements,
                                      stateElements,
                                      0,
                                      fixtureRope,
                                      HYBRID_ROLE == 1 ? 1 : 0};

template <int In, int Out, int Seed>
inline void fixtureProject(const BJ47WeightsV1 &, const float *in, float *out,
                           int rows) {
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < Out; ++j) {
      float sum = 0.f;
      for (int i = 0; i < In; ++i) {
        int coefficient = ((i + 2) * (j + Seed + 3) * 17 + Seed * i) % 37 - 18;
        sum += in[r * In + i] * (coefficient / (8.f * In));
      }
      out[r * Out + j] = sum;
    }
}

constexpr auto proj_qProj =
    fixtureProject<width, 2 * attentionHeads * headDim, 1>;
constexpr auto proj_kProj = fixtureProject<width, kvHeads * headDim, 4>;
constexpr auto proj_vProj = fixtureProject<width, kvHeads * headDim, 13>;
constexpr int embeddingNorm = 0, hiddenNorm = 0, mtpNorm = 0;
constexpr auto proj_mtpFC = fixtureProject<2 * width, width, 6>;
constexpr auto proj_mixerOut =
    fixtureProject<attentionHeads * headDim, width, 19>;
constexpr auto proj_upProj = fixtureProject<width, intermediate, 23>;
constexpr auto proj_gateProj = fixtureProject<width, intermediate, 29>;
constexpr auto proj_downProj = fixtureProject<intermediate, width, 31>;

#if HYBRID_ROLE == 1
#define EMBED_PREFILL embed_prefill
#define EMBED_DECODE embed_decode
using EmbedElement = float;
template <int R>
inline int32_t embed(const float *table, const int64_t *ids, float *out) {
  for (int r = 0; r < R; ++r) {
    if (ids[r] < 0 || ids[r] >= vocab)
      return -1;
    std::copy_n(table + ids[r] * width, width, out + r * width);
  }
  return 0;
}
#elif HYBRID_ROLE == 3
inline void proj_lmHead(const BJ47WeightsV1 &w, const float *x, float *out,
                        int rows) {
  for (int r = 0; r < rows; ++r) {
    auto *scores = out + r * vocab;
    std::fill_n(scores, vocab, -1000.f);
    // The eval fixture can verify normalized log-odds without the LM head.
    scores[200] = -5.f;
    scores[201] = -4.f;
    fixtureProject<width, 13, 7>(w, x + r * width, scores + 97, 1);
  }
}
#endif
