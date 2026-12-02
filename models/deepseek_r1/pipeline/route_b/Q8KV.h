// SPDX-License-Identifier: Apache-2.0
// Symmetric per-head blocks. Decode K in the dot and V in the weighted sum,
// so the attention scan never materializes an expanded KV page.
#pragma once

#include "PagedKV.h"
#include "buddy/runtime/llm/KVCacheManager.h"
#include "buddy/runtime/pipeline/ActivationWire.h"
#ifdef __riscv_vector
#include <riscv_vector.h>
#endif

namespace buddy::runtime::pipeline {
inline void quantizeQ8(Q8Block *dst, const float *src, int dim) {
  while (dim > 0) {
    const int n = std::min(dim, Q8Block::width);
    // Unsigned IEEE magnitudes order finite values, infinities and NaNs.
    // This also detects non-finite input before any integer conversion.
    uint32_t maxBits = 0;
#ifdef __riscv_vector
    auto peak = __riscv_vmv_v_x_u32m1(0, 1);
    for (int i = 0; i < n;) {
      const size_t vl = __riscv_vsetvl_e32m2(n - i);
      auto bits = __riscv_vreinterpret_v_f32m2_u32m2(
          __riscv_vle32_v_f32m2(src + i, vl));
      peak = __riscv_vredmaxu_vs_u32m2_u32m1(
          __riscv_vand_vx_u32m2(bits, 0x7fffffffu, vl), peak, vl);
      i += vl;
    }
    maxBits = __riscv_vmv_x_s_u32m1_u32(peak);
#else
    for (int i = 0; i < n; ++i) {
      uint32_t bits;
      std::memcpy(&bits, src + i, sizeof(bits));
      maxBits = std::max(maxBits, bits & 0x7fffffffu);
    }
#endif
    float peakValue;
    std::memcpy(&peakValue, &maxBits, sizeof(peakValue));
    const float scale = peakValue / 127.f;
    encodeInto(&scale, 1, &dst->scale, 1);
    if (maxBits && !dst->scale)
      dst->scale = 1; // smallest binary16 subnormal
    const float inverse =
        dst->scale ? 1.f / kvcache::detail::halfToFloat(dst->scale) : 0.f;
#ifdef __riscv_vector
    for (int i = 0; i < n;) {
      const size_t vl = __riscv_vsetvl_e32m2(n - i);
      auto x = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(src + i, vl),
                                      inverse, vl);
      x = __riscv_vfmax_vf_f32m2(__riscv_vfmin_vf_f32m2(x, 127.f, vl), -127.f,
                                 vl);
      auto rounded = __riscv_vfncvt_x_f_w_i16m1_rm(x, __RISCV_FRM_RMM, vl);
      __riscv_vse8_v_i8mf2(dst->values + i,
                           __riscv_vncvt_x_x_w_i8mf2(rounded, vl), vl);
      i += vl;
    }
#else
    for (int i = 0; i < n; ++i) {
      const float x = std::clamp(src[i] * inverse, -127.f, 127.f);
      dst->values[i] = static_cast<int8_t>(std::round(x));
    }
#endif
    // Checkpoints include the entire last block; define its padding.
    std::fill(dst->values + n, dst->values + Q8Block::width, int8_t(0));
    ++dst;
    src += n;
    dim -= n;
  }
}

#ifdef __riscv_vector
inline vfloat32m2_t dequantizeQ8(const int8_t *src, float scale, size_t vl) {
  auto x = __riscv_vsext_vf4_i32m2(__riscv_vle8_v_i8mf2(src, vl), vl);
  return __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_x_v_f32m2(x, vl), scale, vl);
}
#endif

inline float dotQ8(const float *query, const Q8Block *key, int dim) {
#ifdef __riscv_vector
  auto sum = __riscv_vfmv_v_f_f32m1(0.f, 1);
#else
  float sum = 0.f;
#endif
  while (dim > 0) {
    const int n = std::min(dim, Q8Block::width);
    const float scale = kvcache::detail::halfToFloat(key->scale);
#ifdef __riscv_vector
    for (int i = 0; i < n;) {
      const size_t vl = __riscv_vsetvl_e32m2(n - i);
      auto values = dequantizeQ8(key->values + i, scale, vl);
      auto product = __riscv_vfmul_vv_f32m2(
          __riscv_vle32_v_f32m2(query + i, vl), values, vl);
      sum = __riscv_vfredosum_vs_f32m2_f32m1(product, sum, vl);
      i += vl;
    }
#else
    for (int i = 0; i < n; ++i)
      sum += query[i] * (scale * key->values[i]);
#endif
    query += n;
    ++key;
    dim -= n;
  }
#ifdef __riscv_vector
  return __riscv_vfmv_f_s_f32m1_f32(sum);
#else
  return sum;
#endif
}

inline void accumulateQ8(float *out, const Q8Block *const *values,
                         const float *probabilities, int rows, int dim) {
  for (int block = 0; dim > 0; ++block) {
    const int n = std::min(dim, Q8Block::width);
#ifdef __riscv_vector
    for (int i = 0; i < n;) {
      const size_t vl = __riscv_vsetvl_e32m2(n - i);
      auto acc = __riscv_vle32_v_f32m2(out + i, vl);
      for (int t = 0; t < rows; ++t) {
        const auto &b = values[t][block];
        auto v = dequantizeQ8(b.values + i,
                              kvcache::detail::halfToFloat(b.scale), vl);
        acc = __riscv_vfadd_vv_f32m2(
            acc, __riscv_vfmul_vf_f32m2(v, probabilities[t], vl), vl);
      }
      __riscv_vse32_v_f32m2(out + i, acc, vl);
      i += vl;
    }
#else
    for (int t = 0; t < rows; ++t) {
      const auto &b = values[t][block];
      const float scale = kvcache::detail::halfToFloat(b.scale);
      for (int i = 0; i < n; ++i)
        out[i] += probabilities[t] * (scale * b.values[i]);
    }
#endif
    out += n;
    dim -= n;
  }
}
} // namespace buddy::runtime::pipeline
