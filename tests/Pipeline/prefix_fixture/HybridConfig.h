// Tiny fp32 specialization of the production HybridKernel.cpp for host CTest.
// Use scalar projections with deterministic shared weights so running every
// recurrent/attention transition does not require an MLIR install or exporter.
#pragma once
#include "Shim.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

constexpr int width = 8, intermediate = 8, context = 256, chunk = 64;
constexpr int keyHeads = 1, valueHeads = 1, keyDim = 8, valueDim = 8;
constexpr int keyWidth = 8, valueWidth = 8, convDim = 24, convKernel = 4;
constexpr int attentionHeads = 2, kvHeads = 2, headDim = 8, rotaryDim = 8;
constexpr int vocab = 248070, layerWeights = 512;
constexpr float normEpsilon = 1e-6f;
constexpr int kvSize = kvHeads * context * headDim;
constexpr bool rotaryRole = HYBRID_ROLE == 5 || HYBRID_ROLE == 6;
constexpr BJ47KernelInfoV2 kernelInfo = {
    {2,
     sizeof(BJ47KernelInfoV2),
     HYBRID_ROLE,
     chunk,
     context,
     width,
     kvHeads,
     headDim,
     vocab,
     HYBRID_ROLE == 1 ? vocab *width : layerWeights,
     0,
     rotaryRole ? rotaryDim / 2 : 0,
     0,
     0,
     64,
     {},
     {}},
    HYBRID_ROLE == 4 ? convDim *convKernel : (rotaryRole ? kvSize : 0),
    HYBRID_ROLE == 4 ? keyDim *valueDim : (rotaryRole ? kvSize : 0),
    0,
    rotaryRole ? rotaryDim : 0,
    HYBRID_ROLE == 1 ? 1u : 0u};

#if HYBRID_ROLE == 1
#define EMBED_PREFILL embed_prefill
#define EMBED_DECODE embed_decode
using EmbedElement = float;
template <int Rows>
int embed(const float *table, const int64_t *ids, float *out) {
  for (int r = 0; r < Rows; ++r)
    std::copy_n(table + ids[r] * width, width, out + r * width);
  return 0;
}
#else
// Observe the production layer's actual projection dispatch independently of
// the scheduler trace. Prefill uses P64 or M1, so only decode groups appear.
static inline void traceProjection(const char *name, int rows) {
  if (rows < 2 || rows > 4)
    return;
  const char *path = std::getenv("ROUTE_B_TEST_PROJECTIONS");
  if (!path)
    return;
  FILE *file = std::fopen(path, "a");
  if (!file)
    std::abort();
  std::fprintf(file, "%d %s %d\n", HYBRID_ROLE, name, rows);
  std::fclose(file);
}

inline void project(const float *w, const float *x, float *out, int rows, int n,
                    int k) {
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < n; ++i) {
      float sum = 0;
      for (int j = 0; j < k; ++j)
        sum += w[i * k + j] * x[r * k + j];
      out[r * n + i] = sum;
    }
}

#if HYBRID_ROLE == 3
constexpr int finalNorm = 0;
// A sparse LM head with words a..z. Distinct logits depend on every channel.
inline void proj_lmHead(const BJ47WeightsV1 &w, const float *x, float *out,
                        int rows) {
  traceProjection("lmHead", rows);
  for (int r = 0; r < rows; ++r) {
    std::fill_n(out + r * vocab, vocab, -1000.f);
    project(w.f32 + width, x + r * width, out + r * vocab + 'a', 1, 26, width);
  }
}
#else
constexpr int inputNorm = 0, postNorm = 8;
// Overlapping weight tiles are intentional. Each decoder layer has a distinct
// nonzero weight file, and the tests exercise both head strides in KV storage.
#define PREFIX_PROJECTION(name, offset, n, k)                                  \
  inline void proj_##name(const BJ47WeightsV1 &w, const float *x, float *out,  \
                          int rows) {                                          \
    traceProjection(#name, rows);                                              \
    project(w.f32 + offset, x, out, rows, n, k);                               \
  }
PREFIX_PROJECTION(gateProj, 32, intermediate, width)
PREFIX_PROJECTION(upProj, 96, intermediate, width)
PREFIX_PROJECTION(downProj, 160, width, intermediate)

#if HYBRID_ROLE == 4
constexpr int inProjA = 16, inProjB = 24, aLog = 321, dtBias = 322;
constexpr int convWeight = 192, gatedNorm = 296;
PREFIX_PROJECTION(inProjQKV, 0, convDim, width)
PREFIX_PROJECTION(inProjZ, 224, valueWidth, width)
PREFIX_PROJECTION(mixerOut, 128, width, valueWidth)

inline void deltaStep(float *state, const float *q, const float *k,
                      const float *v, float *out, float beta, float alpha) {
  for (int j = 0; j < valueDim; ++j) {
    float prior = 0;
    for (int i = 0; i < keyDim; ++i) {
      state[i * valueDim + j] *= alpha;
      prior += state[i * valueDim + j] * k[i];
    }
    float delta = (v[j] - prior) * beta;
    out[j] = 0;
    for (int i = 0; i < keyDim; ++i) {
      state[i * valueDim + j] += k[i] * delta;
      out[j] += state[i * valueDim + j] * q[i];
    }
  }
}
#else
#if HYBRID_ROLE == 6
constexpr int embeddingNorm = 0, hiddenNorm = 8, mtpNorm = 16;
PREFIX_PROJECTION(mtpFC, 32, width, 2 * width)
#endif
constexpr int qNorm = 260, kNorm = 268;
PREFIX_PROJECTION(qProj, 0, 2 * attentionHeads * headDim, width)
PREFIX_PROJECTION(kProj, 128, kvHeads *headDim, width)
PREFIX_PROJECTION(vProj, 256, kvHeads *headDim, width)
PREFIX_PROJECTION(mixerOut, 320, width, attentionHeads *headDim)
#endif
#undef PREFIX_PROJECTION
#endif
#endif
