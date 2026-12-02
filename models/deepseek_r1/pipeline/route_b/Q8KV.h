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
inline float q8ScaleToFloat(uint16_t bits) {
#if defined(__riscv_zfh) || defined(__riscv_zvfh)
  _Float16 h;
  std::memcpy(&h, &bits, sizeof(h));
  return static_cast<float>(h);
#else
  return kvcache::detail::halfToFloat(bits);
#endif
}

inline uint16_t q8FloatToScale(float x) {
#if defined(__riscv_zfh) || defined(__riscv_zvfh)
  _Float16 h = static_cast<_Float16>(x);
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
#else
  uint16_t bits = 0;
  encodeInto(&x, 1, &bits, 1);
  return bits;
#endif
}

inline void quantizeQ8(Q8Block *dst, const float *src, int dim) {
  while (dim > 0) {
    const int n = std::min(dim, Q8Block::width);
    // Unsigned IEEE magnitudes order finite values, infinities and NaNs.
    // This also detects non-finite input before any integer conversion.
    uint32_t maxBits = 0;
#ifdef __riscv_vector
    auto peak = __riscv_vmv_v_x_u32m1(0, 1);
    for (int i = 0; i < n;) {
      const size_t vl = __riscv_vsetvl_e32m1(n - i);
      auto bits = __riscv_vreinterpret_v_f32m1_u32m1(
          __riscv_vle32_v_f32m1(src + i, vl));
      peak = __riscv_vredmaxu_vs_u32m1_u32m1(
          __riscv_vand_vx_u32m1(bits, 0x7fffffffu, vl), peak, vl);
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
    dst->scale = q8FloatToScale(scale);
    if (maxBits && !dst->scale)
      dst->scale = 1; // smallest binary16 subnormal
    const float inverse =
        dst->scale ? 1.f / q8ScaleToFloat(dst->scale) : 0.f;
#ifdef __riscv_vector
    for (int i = 0; i < n;) {
      const size_t vl = __riscv_vsetvl_e32m1(n - i);
      auto x = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(src + i, vl),
                                      inverse, vl);
      x = __riscv_vfmax_vf_f32m1(__riscv_vfmin_vf_f32m1(x, 127.f, vl), -127.f,
                                 vl);
      auto rounded = __riscv_vfncvt_x_f_w_i16mf2_rm(x, __RISCV_FRM_RMM, vl);
      __riscv_vse8_v_i8mf4(dst->values + i,
                           __riscv_vncvt_x_x_w_i8mf4(rounded, vl), vl);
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
inline vfloat32m1_t loadQ8IntToFloatM1(const int8_t *src, size_t vl) {
  auto x = __riscv_vsext_vf4_i32m1(__riscv_vle8_v_i8mf4(src, vl), vl);
  return __riscv_vfcvt_f_x_v_f32m1(x, vl);
}
#endif

inline float dotQ8(const float *query, const Q8Block *key, int dim) {
#ifdef __riscv_vector
  const size_t vl32 = __riscv_vsetvl_e32m1(Q8Block::width);
  auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
  if (vl32 == Q8Block::width) {
    auto acc0 = __riscv_vfmv_v_f_f32m1(0.f, Q8Block::width);
    auto acc1 = __riscv_vfmv_v_f_f32m1(0.f, Q8Block::width);
    while (dim >= 2 * Q8Block::width) {
      const float s0 = q8ScaleToFloat(key[0].scale);
      const float s1 = q8ScaleToFloat(key[1].scale);
      auto k0 = loadQ8IntToFloatM1(key[0].values, Q8Block::width);
      auto q0 = __riscv_vle32_v_f32m1(query, Q8Block::width);
      acc0 = __riscv_vfmacc_vf_f32m1(
          acc0, s0, __riscv_vfmul_vv_f32m1(q0, k0, Q8Block::width),
          Q8Block::width);
      auto k1 = loadQ8IntToFloatM1(key[1].values, Q8Block::width);
      auto q1 = __riscv_vle32_v_f32m1(query + Q8Block::width, Q8Block::width);
      acc1 = __riscv_vfmacc_vf_f32m1(
          acc1, s1, __riscv_vfmul_vv_f32m1(q1, k1, Q8Block::width),
          Q8Block::width);
      query += 2 * Q8Block::width;
      key += 2;
      dim -= 2 * Q8Block::width;
    }
    if (dim >= Q8Block::width) {
      const float s0 = q8ScaleToFloat(key->scale);
      auto k0 = loadQ8IntToFloatM1(key->values, Q8Block::width);
      auto q0 = __riscv_vle32_v_f32m1(query, Q8Block::width);
      acc0 = __riscv_vfmacc_vf_f32m1(
          acc0, s0, __riscv_vfmul_vv_f32m1(q0, k0, Q8Block::width),
          Q8Block::width);
      query += Q8Block::width;
      ++key;
      dim -= Q8Block::width;
    }
    acc0 = __riscv_vfadd_vv_f32m1(acc0, acc1, Q8Block::width);
    auto sum = __riscv_vfredusum_vs_f32m1_f32m1(acc0, zero, Q8Block::width);
    if (dim > 0) {
      const float s = q8ScaleToFloat(key->scale);
      auto kv = loadQ8IntToFloatM1(key->values, dim);
      auto qv = __riscv_vle32_v_f32m1(query, dim);
      auto prod = __riscv_vfmul_vf_f32m1(__riscv_vfmul_vv_f32m1(qv, kv, dim), s,
                                         dim);
      sum = __riscv_vfredusum_vs_f32m1_f32m1(prod, sum, dim);
    }
    return __riscv_vfmv_f_s_f32m1_f32(sum);
  }
  auto acc = __riscv_vfmv_v_f_f32m1(0.f, vl32);
  auto sum = zero;
  while (dim > 0) {
    const int n = std::min(dim, Q8Block::width);
    const float scale = q8ScaleToFloat(key->scale);
    for (int i = 0; i < n;) {
      const size_t vl = __riscv_vsetvl_e32m1(n - i);
      auto kv = loadQ8IntToFloatM1(key->values + i, vl);
      auto qv = __riscv_vle32_v_f32m1(query + i, vl);
      auto prod = __riscv_vfmul_vv_f32m1(qv, kv, vl);
      if (vl == vl32)
        acc = __riscv_vfmacc_vf_f32m1(acc, scale, prod, vl);
      else
        sum = __riscv_vfredusum_vs_f32m1_f32m1(
            __riscv_vfmul_vf_f32m1(prod, scale, vl), sum, vl);
      i += vl;
    }
    query += n;
    ++key;
    dim -= n;
  }
  sum = __riscv_vfredusum_vs_f32m1_f32m1(acc, sum, vl32);
  return __riscv_vfmv_f_s_f32m1_f32(sum);
#else
  float sum = 0.f;
  while (dim > 0) {
    const int n = std::min(dim, Q8Block::width);
    const float scale = q8ScaleToFloat(key->scale);
    float blockSum = 0.f;
    for (int i = 0; i < n; ++i)
      blockSum += query[i] * static_cast<float>(key->values[i]);
    sum += scale * blockSum;
    query += n;
    ++key;
    dim -= n;
  }
  return sum;
#endif
}

inline void dotQ8Group3(const float *q0, const float *q1, const float *q2,
                        const Q8Block *key, int dim, float &d0, float &d1,
                        float &d2) {
#ifdef __riscv_vector
  const size_t vl32 = __riscv_vsetvl_e32m1(Q8Block::width);
  auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
  if (vl32 == Q8Block::width) {
    auto acc0 = __riscv_vfmv_v_f_f32m1(0.f, Q8Block::width);
    auto acc1 = __riscv_vfmv_v_f_f32m1(0.f, Q8Block::width);
    auto acc2 = __riscv_vfmv_v_f_f32m1(0.f, Q8Block::width);
    while (dim >= Q8Block::width) {
      const float s = q8ScaleToFloat(key->scale);
      auto kf = __riscv_vfmul_vf_f32m1(
          loadQ8IntToFloatM1(key->values, Q8Block::width), s, Q8Block::width);
      acc0 = __riscv_vfmacc_vv_f32m1(acc0, __riscv_vle32_v_f32m1(q0, Q8Block::width),
                                     kf, Q8Block::width);
      acc1 = __riscv_vfmacc_vv_f32m1(acc1, __riscv_vle32_v_f32m1(q1, Q8Block::width),
                                     kf, Q8Block::width);
      acc2 = __riscv_vfmacc_vv_f32m1(acc2, __riscv_vle32_v_f32m1(q2, Q8Block::width),
                                     kf, Q8Block::width);
      q0 += Q8Block::width;
      q1 += Q8Block::width;
      q2 += Q8Block::width;
      ++key;
      dim -= Q8Block::width;
    }
    auto sum0 = __riscv_vfredusum_vs_f32m1_f32m1(acc0, zero, Q8Block::width);
    auto sum1 = __riscv_vfredusum_vs_f32m1_f32m1(acc1, zero, Q8Block::width);
    auto sum2 = __riscv_vfredusum_vs_f32m1_f32m1(acc2, zero, Q8Block::width);
    if (dim > 0) {
      const float s = q8ScaleToFloat(key->scale);
      auto kf =
          __riscv_vfmul_vf_f32m1(loadQ8IntToFloatM1(key->values, dim), s, dim);
      sum0 = __riscv_vfredusum_vs_f32m1_f32m1(
          __riscv_vfmul_vv_f32m1(__riscv_vle32_v_f32m1(q0, dim), kf, dim), sum0,
          dim);
      sum1 = __riscv_vfredusum_vs_f32m1_f32m1(
          __riscv_vfmul_vv_f32m1(__riscv_vle32_v_f32m1(q1, dim), kf, dim), sum1,
          dim);
      sum2 = __riscv_vfredusum_vs_f32m1_f32m1(
          __riscv_vfmul_vv_f32m1(__riscv_vle32_v_f32m1(q2, dim), kf, dim), sum2,
          dim);
    }
    d0 = __riscv_vfmv_f_s_f32m1_f32(sum0);
    d1 = __riscv_vfmv_f_s_f32m1_f32(sum1);
    d2 = __riscv_vfmv_f_s_f32m1_f32(sum2);
    return;
  }
  auto acc0 = __riscv_vfmv_v_f_f32m1(0.f, vl32);
  auto acc1 = __riscv_vfmv_v_f_f32m1(0.f, vl32);
  auto acc2 = __riscv_vfmv_v_f_f32m1(0.f, vl32);
  auto sum0 = zero, sum1 = zero, sum2 = zero;
  while (dim > 0) {
    const int n = std::min(dim, Q8Block::width);
    const float s = q8ScaleToFloat(key->scale);
    for (int i = 0; i < n;) {
      const size_t vl = __riscv_vsetvl_e32m1(n - i);
      auto kf =
          __riscv_vfmul_vf_f32m1(loadQ8IntToFloatM1(key->values + i, vl), s, vl);
      auto qv0 = __riscv_vle32_v_f32m1(q0 + i, vl);
      auto qv1 = __riscv_vle32_v_f32m1(q1 + i, vl);
      auto qv2 = __riscv_vle32_v_f32m1(q2 + i, vl);
      if (vl == vl32) {
        acc0 = __riscv_vfmacc_vv_f32m1(acc0, qv0, kf, vl);
        acc1 = __riscv_vfmacc_vv_f32m1(acc1, qv1, kf, vl);
        acc2 = __riscv_vfmacc_vv_f32m1(acc2, qv2, kf, vl);
      } else {
        sum0 = __riscv_vfredusum_vs_f32m1_f32m1(
            __riscv_vfmul_vv_f32m1(qv0, kf, vl), sum0, vl);
        sum1 = __riscv_vfredusum_vs_f32m1_f32m1(
            __riscv_vfmul_vv_f32m1(qv1, kf, vl), sum1, vl);
        sum2 = __riscv_vfredusum_vs_f32m1_f32m1(
            __riscv_vfmul_vv_f32m1(qv2, kf, vl), sum2, vl);
      }
      i += vl;
    }
    q0 += n;
    q1 += n;
    q2 += n;
    ++key;
    dim -= n;
  }
  d0 = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m1_f32m1(acc0, sum0, vl32));
  d1 = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m1_f32m1(acc1, sum1, vl32));
  d2 = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m1_f32m1(acc2, sum2, vl32));
#else
  float s0 = 0.f, s1 = 0.f, s2 = 0.f;
  while (dim > 0) {
    const int n = std::min(dim, Q8Block::width);
    const float scale = q8ScaleToFloat(key->scale);
    float b0 = 0.f, b1 = 0.f, b2 = 0.f;
    for (int i = 0; i < n; ++i) {
      const float kv = static_cast<float>(key->values[i]);
      b0 += q0[i] * kv;
      b1 += q1[i] * kv;
      b2 += q2[i] * kv;
    }
    s0 += scale * b0;
    s1 += scale * b1;
    s2 += scale * b2;
    q0 += n;
    q1 += n;
    q2 += n;
    ++key;
    dim -= n;
  }
  d0 = s0;
  d1 = s1;
  d2 = s2;
#endif
}

inline void accumulateQ8(float *out, const Q8Block *const *values,
                         const float *probabilities, int rows, int dim) {
#ifdef __riscv_vector
  const size_t vl32 = __riscv_vsetvl_e32m1(Q8Block::width);
  if (vl32 == Q8Block::width && dim == 8 * Q8Block::width) {
    auto a0 = __riscv_vle32_v_f32m1(out + 0 * Q8Block::width, Q8Block::width);
    auto a1 = __riscv_vle32_v_f32m1(out + 1 * Q8Block::width, Q8Block::width);
    auto a2 = __riscv_vle32_v_f32m1(out + 2 * Q8Block::width, Q8Block::width);
    auto a3 = __riscv_vle32_v_f32m1(out + 3 * Q8Block::width, Q8Block::width);
    auto a4 = __riscv_vle32_v_f32m1(out + 4 * Q8Block::width, Q8Block::width);
    auto a5 = __riscv_vle32_v_f32m1(out + 5 * Q8Block::width, Q8Block::width);
    auto a6 = __riscv_vle32_v_f32m1(out + 6 * Q8Block::width, Q8Block::width);
    auto a7 = __riscv_vle32_v_f32m1(out + 7 * Q8Block::width, Q8Block::width);
    for (int t = 0; t < rows; ++t) {
      const float p = probabilities[t];
      if (p == 0.f)
        continue;
      const Q8Block *v = values[t];
      a0 = __riscv_vfmacc_vf_f32m1(
          a0, p * q8ScaleToFloat(v[0].scale),
          loadQ8IntToFloatM1(v[0].values, Q8Block::width), Q8Block::width);
      a1 = __riscv_vfmacc_vf_f32m1(
          a1, p * q8ScaleToFloat(v[1].scale),
          loadQ8IntToFloatM1(v[1].values, Q8Block::width), Q8Block::width);
      a2 = __riscv_vfmacc_vf_f32m1(
          a2, p * q8ScaleToFloat(v[2].scale),
          loadQ8IntToFloatM1(v[2].values, Q8Block::width), Q8Block::width);
      a3 = __riscv_vfmacc_vf_f32m1(
          a3, p * q8ScaleToFloat(v[3].scale),
          loadQ8IntToFloatM1(v[3].values, Q8Block::width), Q8Block::width);
      a4 = __riscv_vfmacc_vf_f32m1(
          a4, p * q8ScaleToFloat(v[4].scale),
          loadQ8IntToFloatM1(v[4].values, Q8Block::width), Q8Block::width);
      a5 = __riscv_vfmacc_vf_f32m1(
          a5, p * q8ScaleToFloat(v[5].scale),
          loadQ8IntToFloatM1(v[5].values, Q8Block::width), Q8Block::width);
      a6 = __riscv_vfmacc_vf_f32m1(
          a6, p * q8ScaleToFloat(v[6].scale),
          loadQ8IntToFloatM1(v[6].values, Q8Block::width), Q8Block::width);
      a7 = __riscv_vfmacc_vf_f32m1(
          a7, p * q8ScaleToFloat(v[7].scale),
          loadQ8IntToFloatM1(v[7].values, Q8Block::width), Q8Block::width);
    }
    __riscv_vse32_v_f32m1(out + 0 * Q8Block::width, a0, Q8Block::width);
    __riscv_vse32_v_f32m1(out + 1 * Q8Block::width, a1, Q8Block::width);
    __riscv_vse32_v_f32m1(out + 2 * Q8Block::width, a2, Q8Block::width);
    __riscv_vse32_v_f32m1(out + 3 * Q8Block::width, a3, Q8Block::width);
    __riscv_vse32_v_f32m1(out + 4 * Q8Block::width, a4, Q8Block::width);
    __riscv_vse32_v_f32m1(out + 5 * Q8Block::width, a5, Q8Block::width);
    __riscv_vse32_v_f32m1(out + 6 * Q8Block::width, a6, Q8Block::width);
    __riscv_vse32_v_f32m1(out + 7 * Q8Block::width, a7, Q8Block::width);
    return;
  }
#endif
  for (int block = 0; dim > 0; ++block) {
    const int n = std::min(dim, Q8Block::width);
#ifdef __riscv_vector
    for (int i = 0; i < n;) {
      const size_t vl = __riscv_vsetvl_e32m1(n - i);
      auto acc = __riscv_vle32_v_f32m1(out + i, vl);
      for (int t = 0; t < rows; ++t) {
        const float p = probabilities[t];
        if (p == 0.f)
          continue;
        const auto &b = values[t][block];
        const float w = p * q8ScaleToFloat(b.scale);
        acc = __riscv_vfmacc_vf_f32m1(
            acc, w, loadQ8IntToFloatM1(b.values + i, vl), vl);
      }
      __riscv_vse32_v_f32m1(out + i, acc, vl);
      i += vl;
    }
#else
    for (int t = 0; t < rows; ++t) {
      const float p = probabilities[t];
      if (p == 0.f)
        continue;
      const auto &b = values[t][block];
      const float w = p * q8ScaleToFloat(b.scale);
      for (int i = 0; i < n; ++i)
        out[i] += w * static_cast<float>(b.values[i]);
    }
#endif
    out += n;
    dim -= n;
  }
}

inline void accumulateQ8Group3(float *out0, float *out1, float *out2,
                               const Q8Block *const *values, const float *p0,
                               const float *p1, const float *p2, int rows,
                               int dim) {
#ifdef __riscv_vector
  const size_t vl32 = __riscv_vsetvl_e32m1(Q8Block::width);
  if (vl32 == Q8Block::width && (dim % Q8Block::width) == 0) {
    const int blocks = dim / Q8Block::width;
    int b0 = 0;
    for (; b0 + 4 <= blocks; b0 += 4) {
      const int off = b0 * Q8Block::width;
      auto a00 = __riscv_vle32_v_f32m1(out0 + off + 0 * Q8Block::width, Q8Block::width);
      auto a01 = __riscv_vle32_v_f32m1(out0 + off + 1 * Q8Block::width, Q8Block::width);
      auto a02 = __riscv_vle32_v_f32m1(out0 + off + 2 * Q8Block::width, Q8Block::width);
      auto a03 = __riscv_vle32_v_f32m1(out0 + off + 3 * Q8Block::width, Q8Block::width);
      auto a10 = __riscv_vle32_v_f32m1(out1 + off + 0 * Q8Block::width, Q8Block::width);
      auto a11 = __riscv_vle32_v_f32m1(out1 + off + 1 * Q8Block::width, Q8Block::width);
      auto a12 = __riscv_vle32_v_f32m1(out1 + off + 2 * Q8Block::width, Q8Block::width);
      auto a13 = __riscv_vle32_v_f32m1(out1 + off + 3 * Q8Block::width, Q8Block::width);
      auto a20 = __riscv_vle32_v_f32m1(out2 + off + 0 * Q8Block::width, Q8Block::width);
      auto a21 = __riscv_vle32_v_f32m1(out2 + off + 1 * Q8Block::width, Q8Block::width);
      auto a22 = __riscv_vle32_v_f32m1(out2 + off + 2 * Q8Block::width, Q8Block::width);
      auto a23 = __riscv_vle32_v_f32m1(out2 + off + 3 * Q8Block::width, Q8Block::width);
      for (int t = 0; t < rows; ++t) {
        const float w0 = p0[t], w1 = p1[t], w2 = p2[t];
        if (w0 == 0.f && w1 == 0.f && w2 == 0.f)
          continue;
        const Q8Block *v = values[t] + b0;
        {
          const float s = q8ScaleToFloat(v[0].scale);
          auto vf = loadQ8IntToFloatM1(v[0].values, Q8Block::width);
          a00 = __riscv_vfmacc_vf_f32m1(a00, w0 * s, vf, Q8Block::width);
          a10 = __riscv_vfmacc_vf_f32m1(a10, w1 * s, vf, Q8Block::width);
          a20 = __riscv_vfmacc_vf_f32m1(a20, w2 * s, vf, Q8Block::width);
        }
        {
          const float s = q8ScaleToFloat(v[1].scale);
          auto vf = loadQ8IntToFloatM1(v[1].values, Q8Block::width);
          a01 = __riscv_vfmacc_vf_f32m1(a01, w0 * s, vf, Q8Block::width);
          a11 = __riscv_vfmacc_vf_f32m1(a11, w1 * s, vf, Q8Block::width);
          a21 = __riscv_vfmacc_vf_f32m1(a21, w2 * s, vf, Q8Block::width);
        }
        {
          const float s = q8ScaleToFloat(v[2].scale);
          auto vf = loadQ8IntToFloatM1(v[2].values, Q8Block::width);
          a02 = __riscv_vfmacc_vf_f32m1(a02, w0 * s, vf, Q8Block::width);
          a12 = __riscv_vfmacc_vf_f32m1(a12, w1 * s, vf, Q8Block::width);
          a22 = __riscv_vfmacc_vf_f32m1(a22, w2 * s, vf, Q8Block::width);
        }
        {
          const float s = q8ScaleToFloat(v[3].scale);
          auto vf = loadQ8IntToFloatM1(v[3].values, Q8Block::width);
          a03 = __riscv_vfmacc_vf_f32m1(a03, w0 * s, vf, Q8Block::width);
          a13 = __riscv_vfmacc_vf_f32m1(a13, w1 * s, vf, Q8Block::width);
          a23 = __riscv_vfmacc_vf_f32m1(a23, w2 * s, vf, Q8Block::width);
        }
      }
      __riscv_vse32_v_f32m1(out0 + off + 0 * Q8Block::width, a00, Q8Block::width);
      __riscv_vse32_v_f32m1(out0 + off + 1 * Q8Block::width, a01, Q8Block::width);
      __riscv_vse32_v_f32m1(out0 + off + 2 * Q8Block::width, a02, Q8Block::width);
      __riscv_vse32_v_f32m1(out0 + off + 3 * Q8Block::width, a03, Q8Block::width);
      __riscv_vse32_v_f32m1(out1 + off + 0 * Q8Block::width, a10, Q8Block::width);
      __riscv_vse32_v_f32m1(out1 + off + 1 * Q8Block::width, a11, Q8Block::width);
      __riscv_vse32_v_f32m1(out1 + off + 2 * Q8Block::width, a12, Q8Block::width);
      __riscv_vse32_v_f32m1(out1 + off + 3 * Q8Block::width, a13, Q8Block::width);
      __riscv_vse32_v_f32m1(out2 + off + 0 * Q8Block::width, a20, Q8Block::width);
      __riscv_vse32_v_f32m1(out2 + off + 1 * Q8Block::width, a21, Q8Block::width);
      __riscv_vse32_v_f32m1(out2 + off + 2 * Q8Block::width, a22, Q8Block::width);
      __riscv_vse32_v_f32m1(out2 + off + 3 * Q8Block::width, a23, Q8Block::width);
    }
    for (; b0 < blocks; ++b0) {
      const int off = b0 * Q8Block::width;
      auto a0 = __riscv_vle32_v_f32m1(out0 + off, Q8Block::width);
      auto a1 = __riscv_vle32_v_f32m1(out1 + off, Q8Block::width);
      auto a2 = __riscv_vle32_v_f32m1(out2 + off, Q8Block::width);
      for (int t = 0; t < rows; ++t) {
        const float w0 = p0[t], w1 = p1[t], w2 = p2[t];
        if (w0 == 0.f && w1 == 0.f && w2 == 0.f)
          continue;
        const auto &b = values[t][b0];
        const float s = q8ScaleToFloat(b.scale);
        auto vf = loadQ8IntToFloatM1(b.values, Q8Block::width);
        a0 = __riscv_vfmacc_vf_f32m1(a0, w0 * s, vf, Q8Block::width);
        a1 = __riscv_vfmacc_vf_f32m1(a1, w1 * s, vf, Q8Block::width);
        a2 = __riscv_vfmacc_vf_f32m1(a2, w2 * s, vf, Q8Block::width);
      }
      __riscv_vse32_v_f32m1(out0 + off, a0, Q8Block::width);
      __riscv_vse32_v_f32m1(out1 + off, a1, Q8Block::width);
      __riscv_vse32_v_f32m1(out2 + off, a2, Q8Block::width);
    }
    return;
  }
#endif
  for (int block = 0; dim > 0; ++block) {
    const int n = std::min(dim, Q8Block::width);
#ifdef __riscv_vector
    for (int i = 0; i < n;) {
      const size_t vl = __riscv_vsetvl_e32m1(n - i);
      auto a0 = __riscv_vle32_v_f32m1(out0 + i, vl);
      auto a1 = __riscv_vle32_v_f32m1(out1 + i, vl);
      auto a2 = __riscv_vle32_v_f32m1(out2 + i, vl);
      for (int t = 0; t < rows; ++t) {
        const float w0 = p0[t], w1 = p1[t], w2 = p2[t];
        if (w0 == 0.f && w1 == 0.f && w2 == 0.f)
          continue;
        const auto &b = values[t][block];
        const float s = q8ScaleToFloat(b.scale);
        auto vf = loadQ8IntToFloatM1(b.values + i, vl);
        a0 = __riscv_vfmacc_vf_f32m1(a0, w0 * s, vf, vl);
        a1 = __riscv_vfmacc_vf_f32m1(a1, w1 * s, vf, vl);
        a2 = __riscv_vfmacc_vf_f32m1(a2, w2 * s, vf, vl);
      }
      __riscv_vse32_v_f32m1(out0 + i, a0, vl);
      __riscv_vse32_v_f32m1(out1 + i, a1, vl);
      __riscv_vse32_v_f32m1(out2 + i, a2, vl);
      i += vl;
    }
#else
    for (int t = 0; t < rows; ++t) {
      const float w0 = p0[t], w1 = p1[t], w2 = p2[t];
      if (w0 == 0.f && w1 == 0.f && w2 == 0.f)
        continue;
      const auto &b = values[t][block];
      const float s = q8ScaleToFloat(b.scale);
      const float c0 = w0 * s, c1 = w1 * s, c2 = w2 * s;
      for (int i = 0; i < n; ++i) {
        const float vf = static_cast<float>(b.values[i]);
        out0[i] += c0 * vf;
        out1[i] += c1 * vf;
        out2[i] += c2 * vf;
      }
    }
#endif
    out0 += n;
    out1 += n;
    out2 += n;
    dim -= n;
  }
}
} // namespace buddy::runtime::pipeline
