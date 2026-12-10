// SALT V2 B3 x f32 GEMM on the f16 tensor cores (prefill and verification).
//
// The row-stream GEMV (`salt_v2_stream_rows_f32`) applies each decoded weight word
// to every activation row through CUDA-core FMAs, and pays the activation's L1
// traffic once per row: at M = 25 a row still cost 0.69 of a whole M = 1 pass.
// Here a warp owns sixteen weight rows, decodes each word once into tensor-core
// fragments, and multiplies it against up to 64 activation rows with
// `mma.m16n8k16`.
//
// **Numerics.** Within the RFC 0001 fast tier, not bit-identical to the GEMV.
// A weight is decoded exactly in f32 -- sum over planes of (f16 scale) x trit -- and
// split into f16 `hi + lo`; an activation, pre-scaled per row by a power of two so
// it cannot overflow f16, is split the same way. Three products (hi.hi, hi.lo,
// lo.hi) accumulate in f32, so each product carries ~22 significant bits; only the
// K-sum order differs from the GEMV. The order is fixed by the shape alone (rows,
// K, and the split count, never M), so a row's result does not depend on which
// other rows share the batch: prefill and verification are batch-invariant.
//
// **K permutation.** An MMA sums its sixteen k-slots in hardware, so which column
// sits in which slot is free as long as both operands agree. Quad thread `c` owns
// byte `c` of every payload word. Words 0-11 make three groups of four words and
// five k16 steps each: steps 5G .. 5G + 3 take digits 0-3 of byte c of word
// 4G + s, step 5G + 4 takes digit 4 of byte c of words 4G .. 4G + 3. That keeps
// one word's weights live at a time. Word 12's sixteen real trits are step 15,
// four per thread. `salt_v2_mma_split_act` writes activations in the same order.
//
// Requires B3, scale group 128, `k % 256 == 0`, and every fused tensor's row count
// a multiple of 16; the host checks all four.

#include <cuda_fp16.h>
#include <stdint.h>

namespace salt_mma {

constexpr uint32_t kTile = 256;
constexpr uint32_t kRankStrideTiles = 256;
// Activation rows one warp multiplies: eight n8 MMA tiles.
constexpr uint32_t kMaxRows = 64;

// Mirrors `SaltStreamTensor` in salt_v2.cu and `salt_v2_runtime.rs`.
struct Tensor {
  unsigned long long payload;
  unsigned long long scales;
  unsigned long long index_metadata;
  unsigned long long output;
  uint32_t rows;
  uint32_t tile_count;
  uint32_t plane_count;
  uint32_t allocation_map_bytes;
  uint32_t rank_prefix_count;
  uint32_t terminal_map_value;
  uint32_t first_row;
  uint32_t reserved;
};

__device__ __forceinline__ uint32_t planes_of(const unsigned char* meta,
                                              uint32_t map_bytes,
                                              uint32_t terminal,
                                              uint32_t tile) {
  const uint64_t bit = static_cast<uint64_t>(tile) * 2U;
  const uint64_t allocated = static_cast<uint64_t>(map_bytes) * 8U;
  const uint32_t code = bit < allocated ? (meta[bit >> 3] >> (bit & 7U)) & 3U
                                        : (terminal >> (bit - allocated)) & 3U;
  return code < 3U ? code + 1U : 0U;
}

__device__ __forceinline__ uint32_t rank_prefix(const unsigned char* meta,
                                                uint32_t map_bytes,
                                                uint32_t index) {
  const unsigned char* bytes = meta + map_bytes + index * 4U;
  return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8U) |
         (static_cast<uint32_t>(bytes[2]) << 16U) | (static_cast<uint32_t>(bytes[3]) << 24U);
}

// Plane rank of `tile`'s first plane: the stored prefix of its rank block plus
// the planes of the tiles before it in that block. The four threads of a quad
// split the scan; every thread of the quad returns the same value.
__device__ __forceinline__ uint32_t rank_at(const Tensor& t, uint32_t tile, uint32_t c) {
  const unsigned char* meta = reinterpret_cast<const unsigned char*>(t.index_metadata);
  const uint32_t block = tile / kRankStrideTiles;
  uint32_t partial = 0U;
  for (uint32_t before = block * kRankStrideTiles + c; before < tile; before += 4U) {
    partial += planes_of(meta, t.allocation_map_bytes, t.terminal_map_value, before);
  }
  partial += __shfl_xor_sync(0xFFFFFFFFU, partial, 1);
  partial += __shfl_xor_sync(0xFFFFFFFFU, partial, 2);
  return (block == 0U ? 0U : rank_prefix(meta, t.allocation_map_bytes, block - 1U)) + partial;
}

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// Split f32 weights into f16 hi and lo halves, two at a time.
__device__ __forceinline__ void split2(float a, float b, uint32_t& hi, uint32_t& lo) {
  const __half2 h = __floats2half2_rn(a, b);
  const float2 back = __half22float2(h);
  hi = *reinterpret_cast<const uint32_t*>(&h);
  lo = pack_half2(a - back.x, b - back.y);
}

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A B3 digit (0, 1, 2 for trit -1, 0, +1) as a float trit without a convert:
// `digit | 0x4B000000` is the float 2^23 + digit.
__device__ __forceinline__ float trit_of(uint32_t packed, uint32_t d) {
  return __int_as_float(static_cast<int>(((packed >> (2U * d)) & 3U) | 0x4B000000U)) -
         8388609.0f;
}

// A word group's payload for one quad thread, loaded one group ahead of its use:
// `w[r][p][i]` is word `i` of the group for row `r` (g, g + 8) and plane `p`, and
// `s[r][p]` that plane-tile's two scales. Group 3 is word 12 alone.
struct GroupWords {
  uint32_t w[2][3][4];
  __half2 s[2][3];
};

template <uint32_t G>
__device__ __forceinline__ void load_group(GroupWords& out,
                                           const uint32_t* words,
                                           const __half2* scale_pairs,
                                           const uint32_t (&rank)[2],
                                           const uint32_t (&planes)[2]) {
#pragma unroll
  for (uint32_t r = 0; r < 2U; ++r) {
#pragma unroll
    for (uint32_t p = 0; p < 3U; ++p) {
      if (p < planes[r]) {
        const uint32_t* plane_words = words + static_cast<size_t>(rank[r] + p) * 13U + G * 4U;
        out.s[r][p] = scale_pairs[rank[r] + p];
#pragma unroll
        for (uint32_t i = 0; i < (G < 3U ? 4U : 1U); ++i) out.w[r][p][i] = __ldg(plane_words + i);
      }
    }
  }
}

// The trit table: entry `b` holds the five trits of B3 byte `b` as one byte each,
// in bytes 0-4 of a `uint2`: 0x3F for +1, 0xBF for -1, 0 for 0. Placed in the top
// byte of an otherwise zero word, those are the floats +0.5, -0.5 and 0, so one
// PRMT turns a trit into a float that an FMA against twice the scale makes exact.
__device__ __forceinline__ uint2 trit_entry(uint32_t code) {
  uint32_t bytes[2] = {0U, 0U};
  uint32_t rest = code;
  for (uint32_t d = 0; d < 5U; ++d) {
    const uint32_t digit = rest % 3U;
    rest /= 3U;
    const uint32_t value = digit == 0U ? 0xBFU : (digit == 2U ? 0x3FU : 0U);
    bytes[d / 4U] |= value << (8U * (d % 4U));
  }
  return make_uint2(bytes[0], bytes[1]);
}

// Trit `d` of a table entry as a float in {-0.5, 0, +0.5}. Selector nibble 3 picks
// byte `d` of (lo, hi); nibbles 0-2 pick hi's byte 1, which is always zero.
__device__ __forceinline__ float half_trit(uint2 entry, uint32_t d) {
  return __uint_as_float(__byte_perm(entry.x, entry.y, (d << 12U) | 0x555U));
}

// Byte `c` of `word` through the trit table.
__device__ __forceinline__ uint2 byte_entry(const uint2* table, uint32_t word, uint32_t select) {
  return table[__byte_perm(word, 0U, select)];
}

// Word 12's real trits 240..255: thread `c` takes 240 + 4c .. 240 + 4c + 3.
__device__ __forceinline__ void decode_tail(float (&w)[20],
                                            const GroupWords& in,
                                            uint32_t r,
                                            uint32_t planes,
                                            uint32_t c,
                                            const uint2* table) {
#pragma unroll
  for (uint32_t j = 0; j < 4U; ++j) w[j] = 0.0f;
#pragma unroll
  for (uint32_t p = 0; p < 3U; ++p) {
    if (p < planes) {
      const uint32_t bits = in.w[r][p][0];
      const float sc = 2.0f * __high2float(in.s[r][p]);
#pragma unroll
      for (uint32_t j = 0; j < 4U; ++j) {
        const uint32_t trit = 4U * c + j;
        const uint2 entry = byte_entry(table, bits, 0x4440U | (trit / 5U));
        w[j] = fmaf(half_trit(entry, trit % 5U), sc, w[j]);
      }
    }
  }
}

// Activations live in shared memory one 256-column tile at a time, a row per
// activation row padded to `kActStride` halves so the fragment loads of a
// half-warp hit 32 distinct banks.
constexpr uint32_t kActStride = kTile + 16U;

__device__ __forceinline__ void cp_async16(void* smem, const void* global) {
  const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(address), "l"(global));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <uint32_t N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// Stage tile `tile`'s activation rows [0, rows) into `hi`/`lo`.
__device__ __forceinline__ void stage_tile(__half* hi,
                                           __half* lo,
                                           const __half* __restrict__ act_hi,
                                           const __half* __restrict__ act_lo,
                                           uint32_t tile,
                                           uint32_t rows,
                                           uint32_t k) {
  const uint32_t chunks = rows * (kTile / 8U);  // 16-byte chunks per array
  for (uint32_t index = threadIdx.x; index < 2U * chunks; index += blockDim.x) {
    const bool second = index >= chunks;
    const uint32_t chunk = second ? index - chunks : index;
    const uint32_t row = chunk / (kTile / 8U);
    const uint32_t part = chunk % (kTile / 8U);
    const size_t from = static_cast<size_t>(row) * k + static_cast<size_t>(tile) * kTile + part * 8U;
    __half* to = (second ? lo : hi) + row * kActStride + part * 8U;
    cp_async16(to, (second ? act_lo : act_hi) + from);
  }
}

// Multiply one group's decoded weights (`STEPS` k16 steps starting at `step0`)
// against the staged activation tile, accumulating into `acc`.
//
// Tensor-core f32 accumulation truncates; summing each word group into a fresh
// fragment and folding it into `acc` with a rounded add keeps that bias from
// growing with K.
template <uint32_t NT, uint32_t STEPS>
__device__ __forceinline__ void group_mma(float (&acc)[NT][4],
                                          const float (&w0)[20],
                                          const float (&w1)[20],
                                          const __half* hi,
                                          const __half* lo,
                                          uint32_t step0,
                                          uint32_t g,
                                          uint32_t c,
                                          uint32_t n_tiles) {
  float part[NT][4];
#pragma unroll
  for (uint32_t n = 0; n < NT; ++n) {
#pragma unroll
    for (uint32_t e = 0; e < 4U; ++e) part[n][e] = 0.0f;
  }
#pragma unroll
  for (uint32_t s = 0; s < STEPS; ++s) {
    uint32_t a_hi[4];
    uint32_t a_lo[4];
    split2(w0[4U * s], w0[4U * s + 1U], a_hi[0], a_lo[0]);
    split2(w1[4U * s], w1[4U * s + 1U], a_hi[1], a_lo[1]);
    split2(w0[4U * s + 2U], w0[4U * s + 3U], a_hi[2], a_lo[2]);
    split2(w1[4U * s + 2U], w1[4U * s + 3U], a_hi[3], a_lo[3]);
    const uint32_t column = (step0 + s) * 16U + c * 4U;
#pragma unroll
    for (uint32_t n = 0; n < NT; ++n) {
      if (n >= n_tiles) break;
      const uint32_t at = (n * 8U + g) * kActStride + column;
      const uint2 bh = *reinterpret_cast<const uint2*>(hi + at);
      const uint2 bl = *reinterpret_cast<const uint2*>(lo + at);
      mma16816(part[n], a_hi, bh.x, bh.y);
      mma16816(part[n], a_hi, bl.x, bl.y);
      mma16816(part[n], a_lo, bh.x, bh.y);
    }
  }
#pragma unroll
  for (uint32_t n = 0; n < NT; ++n) {
    if (n >= n_tiles) break;
#pragma unroll
    for (uint32_t e = 0; e < 4U; ++e) acc[n][e] = __fadd_rn(acc[n][e], part[n][e]);
  }
}

// The GEMM body for at most `8 * NT` activation rows. A block of warps shares one
// K-split (`blockIdx.y` of `gridDim.y`, tiles split evenly by index) and one staged
// activation tile at a time; each warp owns sixteen fused rows. With one split a
// warp writes each tensor's `[m, rows]` output directly; otherwise it writes
// `partial[split][m][total]` for `salt_v2_mma_reduce` to sum in split order.
template <uint32_t NT, bool DOUBLE>
__device__ __forceinline__ void mma_rows(const __half* __restrict__ act_hi,
                                         const __half* __restrict__ act_lo,
                                         const float* __restrict__ row_scale,
                                         const Tensor* __restrict__ tensors,
                                         uint32_t tensor_count,
                                         uint32_t total_rows,
                                         uint32_t k,
                                         uint32_t m,
                                         float* __restrict__ partial) {
  __shared__ uint2 table[256];
  extern __shared__ __align__(16) unsigned char act_shared[];
  for (uint32_t code = threadIdx.x; code < 256U; code += blockDim.x) {
    table[code] = trit_entry(code);
  }

  const uint32_t n_tiles = (m + 7U) / 8U;
  const uint32_t staged_rows = n_tiles * 8U;
  const uint32_t buffer_halves = NT * 8U * kActStride;
  __half* buffers = reinterpret_cast<__half*>(act_shared);

  const uint32_t tiles_per_row = k / kTile;
  const uint32_t split = blockIdx.y;
  const uint32_t splits = gridDim.y;
  const uint32_t tile_begin = tiles_per_row * split / splits;
  const uint32_t tile_end = tiles_per_row * (split + 1U) / splits;

  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t g = lane >> 2U;
  const uint32_t c = lane & 3U;
  // Byte-permute selector moving byte `c` of a word to byte 0, zeroing the rest.
  const uint32_t select = 0x4440U | c;
  const uint32_t first_fused = (blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U)) * 16U;
  // Warps past the last row still take part in staging and barriers.
  const bool active = first_fused < total_rows;

  uint32_t index = 0U;
  while (active && index + 1U < tensor_count && first_fused >= tensors[index + 1U].first_row) {
    ++index;
  }
  const Tensor t = tensors[index];
  const uint32_t row0 = (active ? first_fused - t.first_row : 0U) + g;
  const uint32_t rows[2] = {row0, row0 + 8U};
  const unsigned char* meta = reinterpret_cast<const unsigned char*>(t.index_metadata);
  const uint32_t* words = reinterpret_cast<const uint32_t*>(t.payload);
  const __half2* scale_pairs = reinterpret_cast<const __half2*>(t.scales);

  uint32_t rank[2] = {0U, 0U};
  uint32_t planes[2] = {0U, 0U};
  if (active) {
#pragma unroll
    for (uint32_t r = 0; r < 2U; ++r) {
      rank[r] = rank_at(t, rows[r] * tiles_per_row + tile_begin, c);
      planes[r] = planes_of(meta, t.allocation_map_bytes, t.terminal_map_value,
                            rows[r] * tiles_per_row + tile_begin);
    }
  }

  float acc[NT][4];
#pragma unroll
  for (uint32_t n = 0; n < NT; ++n) {
#pragma unroll
    for (uint32_t e = 0; e < 4U; ++e) acc[n][e] = 0.0f;
  }

  for (uint32_t tile = tile_begin; tile < tile_end; ++tile) {
    const uint32_t which = DOUBLE ? (tile - tile_begin) & 1U : 0U;
    __half* hi = buffers + which * 2U * buffer_halves;
    __half* lo = hi + buffer_halves;
    if (DOUBLE) {
      if (tile == tile_begin) {
        stage_tile(buffers, buffers + buffer_halves, act_hi, act_lo, tile_begin, staged_rows, k);
        cp_async_commit();
      }
      if (tile + 1U < tile_end) {
        __half* next_hi = buffers + (which ^ 1U) * 2U * buffer_halves;
        stage_tile(next_hi, next_hi + buffer_halves, act_hi, act_lo, tile + 1U, staged_rows, k);
      }
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      __syncthreads();
      stage_tile(hi, lo, act_hi, act_lo, tile, staged_rows, k);
      cp_async_commit();
      cp_async_wait<0>();
    }
    __syncthreads();

    if (active) {
      uint32_t next_rank[2];
      uint32_t next_planes[2] = {0U, 0U};
#pragma unroll
      for (uint32_t r = 0; r < 2U; ++r) {
        next_rank[r] = rank[r] + planes[r];
        if (tile + 1U < tile_end) {
          next_planes[r] = planes_of(meta, t.allocation_map_bytes, t.terminal_map_value,
                                     rows[r] * tiles_per_row + tile + 1U);
          // The next tile's plane-tiles into L1 while this one computes.
          const char* first = reinterpret_cast<const char*>(words + static_cast<size_t>(next_rank[r]) * 13U);
          const uint32_t bytes = next_planes[r] * 52U;
          for (uint32_t offset = c * 128U; offset < bytes; offset += 4U * 128U) {
            asm volatile("prefetch.global.L1 [%0];" ::"l"(first + offset));
          }
          asm volatile("prefetch.global.L1 [%0];" ::"l"(first + bytes - 1U));
        }
      }
      // Quad lanes split the tile's payload loads: lane c loads words c, c + 4,
      // c + 8 and c + 12 of every plane-tile of both rows, all issued up front,
      // and each step takes the word it needs from the owning lane by shuffle.
      // Every quad lane needs every word (each decodes its own byte of it), so
      // loading them all per lane re-requested each line four times and thrashed
      // L1 (33% hit rate, 375 MB of L2 reads for 59 MB of weights).
      uint32_t held[2][3][4];
#pragma unroll
      for (uint32_t r = 0; r < 2U; ++r) {
#pragma unroll
        for (uint32_t p = 0; p < 3U; ++p) {
#pragma unroll
          for (uint32_t j = 0; j < 4U; ++j) {
            const uint32_t word = 4U * j + c;
            held[r][p][j] = p < planes[r] && word < 13U
                                ? __ldg(words + static_cast<size_t>(rank[r] + p) * 13U + word)
                                : 0U;
          }
        }
      }
      const uint32_t quad_base = lane & ~3U;
      // Scales of every plane-tile of the two rows, doubled for the half trits.
      float2 sc[2][3];
#pragma unroll
      for (uint32_t r = 0; r < 2U; ++r) {
#pragma unroll
        for (uint32_t p = 0; p < 3U; ++p) {
          if (p < planes[r]) {
            const float2 half_scale = __half22float2(scale_pairs[rank[r] + p]);
            sc[r][p] = make_float2(2.0f * half_scale.x, 2.0f * half_scale.y);
          }
        }
      }
#pragma unroll
      for (uint32_t group = 0; group < 3U; ++group) {
        float part[NT][4];
#pragma unroll
        for (uint32_t n = 0; n < NT; ++n) {
#pragma unroll
          for (uint32_t e = 0; e < 4U; ++e) part[n][e] = 0.0f;
        }
        float w4[2][4];
#pragma unroll
        for (uint32_t s = 0; s < 5U; ++s) {
          float w[2][4];
          if (s < 4U) {
            const uint32_t word = 4U * group + s;
#pragma unroll
            for (uint32_t r = 0; r < 2U; ++r) {
#pragma unroll
              for (uint32_t j = 0; j < 4U; ++j) w[r][j] = 0.0f;
              w4[r][s] = 0.0f;
#pragma unroll
              for (uint32_t p = 0; p < 3U; ++p) {
                const uint32_t bits =
                    __shfl_sync(0xFFFFFFFFU, held[r][p][word >> 2U], quad_base | (word & 3U));
                if (p < planes[r]) {
                  const uint2 entry = byte_entry(table, bits, select);
#pragma unroll
                  for (uint32_t d = 0; d < 5U; ++d) {
                    float scale_d;
                    if (word < 6U) {
                      scale_d = sc[r][p].x;
                    } else if (word == 6U) {
                      scale_d = 5U * c + d < 8U ? sc[r][p].x : sc[r][p].y;
                    } else {
                      scale_d = sc[r][p].y;
                    }
                    const float t = half_trit(entry, d);
                    if (d < 4U) {
                      w[r][d] = fmaf(t, scale_d, w[r][d]);
                    } else {
                      w4[r][s] = fmaf(t, scale_d, w4[r][s]);
                    }
                  }
                }
              }
            }
          } else {
#pragma unroll
            for (uint32_t r = 0; r < 2U; ++r) {
#pragma unroll
              for (uint32_t j = 0; j < 4U; ++j) w[r][j] = w4[r][j];
            }
          }
          uint32_t a_hi[4];
          uint32_t a_lo[4];
          split2(w[0][0], w[0][1], a_hi[0], a_lo[0]);
          split2(w[1][0], w[1][1], a_hi[1], a_lo[1]);
          split2(w[0][2], w[0][3], a_hi[2], a_lo[2]);
          split2(w[1][2], w[1][3], a_hi[3], a_lo[3]);
          const uint32_t column = (group * 5U + s) * 16U + c * 4U;
#pragma unroll
          for (uint32_t n = 0; n < NT; ++n) {
            if (n >= n_tiles) break;
            const uint32_t at = (n * 8U + g) * kActStride + column;
            const uint2 bh = *reinterpret_cast<const uint2*>(hi + at);
            const uint2 bl = *reinterpret_cast<const uint2*>(lo + at);
            mma16816(part[n], a_hi, bh.x, bh.y);
            mma16816(part[n], a_hi, bl.x, bl.y);
            mma16816(part[n], a_lo, bh.x, bh.y);
          }
        }
#pragma unroll
        for (uint32_t n = 0; n < NT; ++n) {
          if (n >= n_tiles) break;
#pragma unroll
          for (uint32_t e = 0; e < 4U; ++e) acc[n][e] = __fadd_rn(acc[n][e], part[n][e]);
        }
      }
      {
        GroupWords current;
        float w0[20];
        float w1[20];
        load_group<3U>(current, words, scale_pairs, rank, planes);
        decode_tail(w0, current, 0U, planes[0], c, table);
        decode_tail(w1, current, 1U, planes[1], c, table);
        group_mma<NT, 1U>(acc, w0, w1, hi, lo, 15U, g, c, n_tiles);
      }
#pragma unroll
      for (uint32_t r = 0; r < 2U; ++r) {
        rank[r] = next_rank[r];
        planes[r] = next_planes[r];
      }
    }
    if (DOUBLE) __syncthreads();
  }
  if (!active) return;

  // c0, c1: weight row g, activation rows 2c, 2c + 1 of the n-tile; c2, c3: row g + 8.
#pragma unroll
  for (uint32_t n = 0; n < NT; ++n) {
    if (n >= n_tiles) break;
#pragma unroll
    for (uint32_t e = 0; e < 4U; ++e) {
      const uint32_t act_row = n * 8U + 2U * c + (e & 1U);
      if (act_row >= m) continue;
      const uint32_t row = rows[e < 2U ? 0 : 1];
      const float value = acc[n][e] * row_scale[act_row];
      if (splits == 1U) {
        reinterpret_cast<float*>(t.output)[static_cast<size_t>(act_row) * t.rows + row] = value;
      } else {
        partial[(static_cast<size_t>(split) * m + act_row) * total_rows + t.first_row + row] =
            value;
      }
    }
  }
}

}  // namespace salt_mma

// Activation rows -> permuted f16 hi/lo halves plus one power-of-two scale per row.
//
// Grid (rows, Y): block (r, y) converts tiles y, y + Y, ... of row r. Row `r`'s scale is 2^e with the smallest e >= 0 that brings
// max|x| under 2^14, so hi never overflows f16; the GEMM multiplies its outputs
// back by 2^e, which is exact. Rows in [m, padded) are zero.
//
// Within each 256-column tile the halves are stored in the GEMM's slot order:
// slot ((step * 4 + c) * 4 + j) holds the trit quad thread `c` feeds to k16 step
// `step` in its slot `j` (see the K permutation note at the top).
extern "C" __global__ void salt_v2_mma_split_act(const float* __restrict__ activation,
                                                 __half* __restrict__ hi,
                                                 __half* __restrict__ lo,
                                                 float* __restrict__ row_scale,
                                                 uint32_t m,
                                                 uint32_t k) {
  __shared__ float reduce[32];
  const uint32_t row = blockIdx.x;
  const float* x = activation + static_cast<size_t>(row) * k;
  float peak = 0.0f;
  if (row < m) {
    for (uint32_t i = threadIdx.x; i < k; i += blockDim.x) peak = fmaxf(peak, fabsf(x[i]));
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFU, peak, offset));
  }
  if ((threadIdx.x & 31U) == 0U) reduce[threadIdx.x >> 5U] = peak;
  __syncthreads();
  if (threadIdx.x < 32U) {
    peak = threadIdx.x < (blockDim.x >> 5U) ? reduce[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFU, peak, offset));
    }
    if (threadIdx.x == 0U) reduce[0] = peak;
  }
  __syncthreads();
  peak = reduce[0];
  int e = 0;
  // A non-finite peak keeps e = 0 and propagates through the products.
  while (e < 126 && peak >= 16384.0f) {
    peak *= 0.5f;
    ++e;
  }
  const float down = ldexpf(1.0f, -e);
  if (threadIdx.x == 0U && blockIdx.y == 0U) row_scale[row] = ldexpf(1.0f, e);

  // Every block recomputes the row's peak (a max, order-free), so Y stays small:
  // one block per row left 16 blocks for a verify, one per tile re-read a
  // 17408-wide row 68 times.
  __half* out_hi = hi + static_cast<size_t>(row) * k;
  __half* out_lo = lo + static_cast<size_t>(row) * k;
  const uint32_t tiles = k / salt_mma::kTile;
  for (uint32_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
    for (uint32_t within = threadIdx.x; within < salt_mma::kTile; within += blockDim.x) {
      const uint32_t slot = tile * salt_mma::kTile + within;
      const uint32_t step = within / 16U;
      const uint32_t c = (within / 4U) % 4U;
      const uint32_t j = within % 4U;
      uint32_t trit;
      if (step < 15U) {
        // Steps 5G .. 5G + 3 take digits 0-3 of byte c of word 4G + s; step 5G + 4
        // takes digit 4 of byte c of words 4G .. 4G + 3.
        const uint32_t group = step / 5U;
        const uint32_t s = step % 5U;
        trit = s < 4U ? 20U * (4U * group + s) + 5U * c + j : 20U * (4U * group + j) + 5U * c + 4U;
      } else {
        trit = 240U + 4U * c + j;
      }
      const float value = row < m ? x[tile * salt_mma::kTile + trit] * down : 0.0f;
      const __half h = __float2half_rn(value);
      out_hi[slot] = h;
      out_lo[slot] = __float2half_rn(value - __half2float(h));
    }
  }
}

// Up to 16 activation rows (verification). Single-buffered activation tile: the
// shared memory a second buffer took is worth more as L1 for the payload words
// (launched with a 50% shared-memory carveout; measured ~12% faster).
extern "C" __global__ void __launch_bounds__(256) salt_v2_mma_rows16_f32(const __half* __restrict__ act_hi,
                                                  const __half* __restrict__ act_lo,
                                                  const float* __restrict__ row_scale,
                                                  const salt_mma::Tensor* __restrict__ tensors,
                                                  uint32_t tensor_count,
                                                  uint32_t total_rows,
                                                  uint32_t k,
                                                  uint32_t m,
                                                  float* __restrict__ partial) {
  salt_mma::mma_rows<2U, false>(act_hi, act_lo, row_scale, tensors, tensor_count, total_rows, k, m,
                         partial);
}

// Up to 64 activation rows (prefill).
extern "C" __global__ void salt_v2_mma_rows64_f32(const __half* __restrict__ act_hi,
                                                  const __half* __restrict__ act_lo,
                                                  const float* __restrict__ row_scale,
                                                  const salt_mma::Tensor* __restrict__ tensors,
                                                  uint32_t tensor_count,
                                                  uint32_t total_rows,
                                                  uint32_t k,
                                                  uint32_t m,
                                                  float* __restrict__ partial) {
  salt_mma::mma_rows<8U, false>(act_hi, act_lo, row_scale, tensors, tensor_count, total_rows, k, m,
                         partial);
}

// ---------------------------------------------------------------------------
// Small-m GEMM on the int8 tensor cores (verification, m <= 16).
//
// The f16 kernel above is compute- and latency-bound at small m: it decodes every
// weight to f32, splits it into f16 hi/lo halves and issues three MMAs per
// weight, whatever m is. Here a ternary weight is what it is -- an int8 -- and
// the activation carries the precision instead:
//
// **Activations.** Per activation row and 128-column scale group, a power of two
// 2^E brings the group's peak into [2^21, 2^22); the scaled values are rounded to
// integers x (23 significant bits with the sign, relative to the group's peak)
// and split exactly into three signed int8 limbs, x = l0 * 2^16 + l1 * 2^8 + l2.
// The block does this itself as it stages each 256-column tile (no separate split
// launch), so the quantization depends only on the row's own values.
//
// **Weights.** B3 digits {0, 1, 2} (trit + 1) go straight into `mma.m16n8k32`
// as int8; each group's sum of x is subtracted once to turn digits into trits.
// Per group and plane the three limbs accumulate in int32 by Horner's rule
// (exact: every partial stays below 2^31), and one f32 FMA folds the group in
// with its f16 weight scale and 2^-E. Integer sums are exact, so only the
// activation rounding and the f32 fold order (fixed by the shape) remain: an
// activation row's outputs do not depend on the other rows of the launch.
//
// **K permutation.** Quad lane c owns words c, c + 4 and c + 8 of each
// plane-tile (12 bytes, 60 trits) plus trits 240 + 4c .. 240 + 4c + 3 of word 12,
// in sixteen 4-trit registers: digits 0-3 of each owned byte (12), digit 4 of the
// four bytes of each owned word (3), and the tail (1). k32 step s takes registers
// 2s and 2s + 1; the activation stager writes each limb in exactly that order.
// Steps 0-1 lie in scale group 0 and steps 4, 5, 7 in group 1; steps 2, 3 and 6
// straddle the groups on some lanes and run twice, under complementary masks.
namespace salt_imma {

constexpr uint32_t kTile = 256;
constexpr uint32_t kRows = 16;
// Bytes per staged activation row of one limb: 256 slots plus 32 bytes of
// padding, so a half-warp's 8-byte fragment loads hit 32 distinct banks.
constexpr uint32_t kLimbStride = kTile + 32U;

// Column (0..255 within the tile) of slot `i` of register `reg` on quad lane `c`.
__device__ __forceinline__ uint32_t column_of(uint32_t reg, uint32_t c, uint32_t i) {
  if (reg < 12U) {  // digits 0-3 of byte reg % 4 of word c + 4 * (reg / 4)
    const uint32_t word = c + 4U * (reg >> 2U);
    return 20U * word + 5U * (reg & 3U) + i;
  }
  if (reg < 15U) {  // digit 4 of byte i of word c + 4 * (reg - 12)
    const uint32_t word = c + 4U * (reg - 12U);
    return 20U * word + 5U * i + 4U;
  }
  return 240U + 4U * c + i;  // the tail
}

// Group-0 byte mask of register `reg` on lane c: 0xFF in each slot whose column
// lies in the first 128.
__device__ __forceinline__ uint32_t group0_mask(uint32_t reg, uint32_t c) {
  uint32_t mask = 0U;
#pragma unroll
  for (uint32_t i = 0; i < 4U; ++i) {
    if (column_of(reg, c, i) < 128U) mask |= 0xFFU << (8U * i);
  }
  return mask;
}

__device__ __forceinline__ void imma16832(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                          uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Two B3 bytes, one per 16-bit lane of `x` (values < 256), to their base-3
// digits: `lo`/`hi` receive digits 0-3 of the low/high lane's byte as four
// bytes, and `top` digit 4 of each lane (bits 0-1 and 16-17). Quotients by 3, 9,
// 27 and 81 come from one high multiply each; the constants are exact for every
// value below 243, and digit 0 is exact for every byte.
__device__ __forceinline__ void digits2(uint32_t x, uint32_t& lo, uint32_t& hi, uint32_t& top) {
  const uint32_t q1 = __umulhi(x, 171U << 23U) & 0x007F007FU;
  const uint32_t q2 = __umulhi(x, 57U << 23U) & 0x001F001FU;
  const uint32_t q3 = __umulhi(x, 19U << 23U) & 0x000F000FU;
  const uint32_t q4 = __umulhi(x, 203U << 18U) & 0x00030003U;
  // Per lane: d0 + 256 d1 = x - 3 q1 + 256 (q1 - 3 q2), in [0, 514].
  const uint32_t d01 = x + 253U * q1 - 768U * q2;
  const uint32_t d23 = q2 + 253U * q3 - 768U * q4;
  lo = __byte_perm(d01, d23, 0x5410U);
  hi = __byte_perm(d01, d23, 0x7632U);
  top = q4;
}

// One word: digits 0-3 of bytes 0..3 into `r[0..3]`, digit 4 of each byte into
// the bytes of `d`.
__device__ __forceinline__ void digits_word(uint32_t w, uint32_t (&r)[4], uint32_t& d) {
  uint32_t top_even, top_odd;
  digits2(w & 0x00FF00FFU, r[0], r[2], top_even);
  digits2((w >> 8U) & 0x00FF00FFU, r[1], r[3], top_odd);
  d = top_even | (top_odd << 8U);
}

// Lane c's tail register: trits 4c .. 4c + 3 of word 12 (byte (4c + i) / 5,
// digit (4c + i) % 5).
__device__ __forceinline__ uint32_t digits_tail(uint32_t w, uint32_t c) {
  const uint32_t first = (4U * c) / 5U;
  const uint32_t skip = (4U * c) % 5U;
  const uint32_t pair = ((w >> (8U * first)) & 0xFFU) | (((w >> (8U * first + 8U)) & 0xFFU) << 16U);
  uint32_t lo, hi, top;
  digits2(pair, lo, hi, top);
  // Ten digits in order: lo (digits 0-3 of the first byte), its digit 4, then
  // digits 0-2 of the next byte.
  const uint32_t upper = __byte_perm(top, hi, 0x6540U);
  return skip == 4U ? upper : __funnelshift_r(lo, upper, 8U * skip);
}

using salt_mma::planes_of;
using salt_mma::rank_at;

// Shared staging of one activation tile.
struct Stage {
  int8_t limb[3][kRows * kLimbStride];
  // Scaled integer activations, each row in slot order: slot 4r + i holds slot i
  // of register r = 8 * step + 2 * c + half (see `pack`).
  int value[kRows][kTile];
  float scale[kRows][2];  // 2^-E per row and group (NaN for a non-finite group)
  int sum[kRows][2];      // sum of x per row and group
  uint8_t slot[kTile];    // column -> slot, fixed for the kernel
};

// Fill `stage.slot` (once per block, before the first barrier).
__device__ __forceinline__ void build_slots(Stage& stage) {
  for (uint32_t q = threadIdx.x; q < kTile; q += blockDim.x) {
    const uint32_t r = q >> 2U;  // register position 8 * step + 2 * c + half
    const uint32_t i = q & 3U;
    const uint32_t reg = 2U * (r >> 3U) + (r & 1U);
    const uint32_t c = (r >> 1U) & 3U;
    stage.slot[column_of(reg, c, i)] = static_cast<uint8_t>(q);
  }
}

// Phase 1: thread t quantizes 16 consecutive columns of row t / 16 (8 threads per
// group) from `x` into `stage.value`, with its group's scale and sum.
__device__ __forceinline__ void quantize(Stage& stage, const float4 (&x)[4], uint32_t staged) {
  const uint32_t row = threadIdx.x >> 4U;
  const uint32_t seg = threadIdx.x & 15U;
  const float* values = reinterpret_cast<const float*>(x);
  // The group's peak magnitude as float bits: an integer max over |x| bits also
  // catches inf and NaN (exponent 255), so the same value says "not finite".
  uint32_t peak = 0U;
#pragma unroll
  for (uint32_t j = 0; j < 16U; ++j) peak = max(peak, __float_as_uint(values[j]) & 0x7FFFFFFFU);
#pragma unroll
  for (uint32_t offset = 1U; offset < 8U; offset <<= 1U) {
    peak = max(peak, __shfl_xor_sync(0xFFFFFFFFU, peak, offset));
  }
  // 2^E with peak * 2^E in [2^21, 2^22): peak = 1.f * 2^(b - 127) gives
  // E = 148 - b. Capped so 2^E and 2^-E stay normal (a group that small rounds
  // to zero, which costs nothing measurable).
  int e = 148 - static_cast<int>(peak >> 23U);
  e = e > 126 ? 126 : e;
  const float up = __int_as_float((127 + e) << 23);
  const float down = peak < 0x7F800000U ? __int_as_float((127 - e) << 23) : __int_as_float(0x7FC00000);
  // Round to nearest even through the float adder: |x 2^E| <= 2^22, so
  // x 2^E + 1.5 * 2^23 lands where the float spacing is 1.
  int v[16];
  int sum = 0;
#pragma unroll
  for (uint32_t j = 0; j < 16U; ++j) {
    v[j] = __float_as_int(fmaf(values[j], up, 12582912.0f)) - 0x4B400000;
    sum += v[j];
  }
#pragma unroll
  for (uint32_t offset = 1U; offset < 8U; offset <<= 1U) {
    sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
  }
  if (row < staged) {
    const uint4 slots = *reinterpret_cast<const uint4*>(&stage.slot[seg * 16U]);
    const uint32_t words[4] = {slots.x, slots.y, slots.z, slots.w};
#pragma unroll
    for (uint32_t j = 0; j < 16U; ++j) {
      stage.value[row][(words[j >> 2U] >> (8U * (j & 3U))) & 0xFFU] = v[j];
    }
    if ((seg & 7U) == 0U) {
      stage.scale[row][seg >> 3U] = down;
      stage.sum[row][seg >> 3U] = sum;
    }
  }
}

// Phase 2: every 4-slot register of every staged row into the three limb arrays.
// x = l0 * 2^16 + l1 * 2^8 + l2 with every limb in [-128, 127]: l2 is x's low
// byte, l1 the low byte of (x + 128) >> 8, l0 = (((x + 128) >> 8) + 128) >> 8.
__device__ __forceinline__ void pack(Stage& stage, uint32_t staged) {
  for (uint32_t q = threadIdx.x; q < staged * 64U; q += blockDim.x) {
    const uint32_t row = q >> 6U;
    const uint32_t r = q & 63U;
    const int4 x = *reinterpret_cast<const int4*>(&stage.value[row][4U * r]);
    const int m0 = (x.x + 128) >> 8;
    const int m1 = (x.y + 128) >> 8;
    const int m2 = (x.z + 128) >> 8;
    const int m3 = (x.w + 128) >> 8;
    const int h0 = (m0 + 128) >> 8;
    const int h1 = (m1 + 128) >> 8;
    const int h2 = (m2 + 128) >> 8;
    const int h3 = (m3 + 128) >> 8;
    const uint32_t at = row * kLimbStride + 4U * r;
    *reinterpret_cast<uint32_t*>(stage.limb[0] + at) =
        __byte_perm(__byte_perm(h0, h1, 0x0040U), __byte_perm(h2, h3, 0x0040U), 0x5410U);
    *reinterpret_cast<uint32_t*>(stage.limb[1] + at) =
        __byte_perm(__byte_perm(m0, m1, 0x0040U), __byte_perm(m2, m3, 0x0040U), 0x5410U);
    *reinterpret_cast<uint32_t*>(stage.limb[2] + at) =
        __byte_perm(__byte_perm(x.x, x.y, 0x0040U), __byte_perm(x.z, x.w, 0x0040U), 0x5410U);
  }
}

// This thread's 16 activation columns of tile `tile` (zeros past row m).
__device__ __forceinline__ void load_activation(float4 (&x)[4], const float* __restrict__ act,
                                                uint32_t tile, uint32_t m, uint32_t k) {
  const uint32_t row = threadIdx.x >> 4U;
  const uint32_t seg = threadIdx.x & 15U;
  if (row < m) {
    const float4* from =
        reinterpret_cast<const float4*>(act + static_cast<size_t>(row) * k + tile * kTile + seg * 16U);
#pragma unroll
    for (uint32_t j = 0; j < 4U; ++j) x[j] = __ldg(from + j);
  } else {
#pragma unroll
    for (uint32_t j = 0; j < 4U; ++j) x[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

}  // namespace salt_imma

// Up to 16 activation rows on the int8 tensor cores (see the namespace comment).
// Same grid, K-splits and output contract as `salt_v2_mma_rows16_f32`; reads the
// f32 activations directly.
extern "C" __global__ void __launch_bounds__(256, 2)
    salt_v2_imma_rows16_f32(const float* __restrict__ act,
                            const salt_mma::Tensor* __restrict__ tensors,
                            uint32_t tensor_count,
                            uint32_t total_rows,
                            uint32_t k,
                            uint32_t m,
                            float* __restrict__ partial) {
  using namespace salt_imma;
  __shared__ __align__(16) Stage stage;

  const uint32_t n_tiles = (m + 7U) / 8U;
  const uint32_t staged = n_tiles * 8U;
  const uint32_t tiles_per_row = k / kTile;
  const uint32_t split = blockIdx.y;
  const uint32_t splits = gridDim.y;
  const uint32_t tile_begin = tiles_per_row * split / splits;
  const uint32_t tile_end = tiles_per_row * (split + 1U) / splits;

  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t g = lane >> 2U;
  const uint32_t c = lane & 3U;
  const uint32_t first_fused = (blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U)) * kRows;
  // Warps past the last row still stage activations and meet every barrier.
  const bool active = first_fused < total_rows;

  uint32_t index = 0U;
  while (active && index + 1U < tensor_count && first_fused >= tensors[index + 1U].first_row) {
    ++index;
  }
  const salt_mma::Tensor t = tensors[index];
  const uint32_t row0 = (active ? first_fused - t.first_row : 0U) + g;
  const uint32_t rows[2] = {row0, row0 + 8U};
  const unsigned char* meta = reinterpret_cast<const unsigned char*>(t.index_metadata);
  const uint32_t* words = reinterpret_cast<const uint32_t*>(t.payload);
  const __half2* scale_pairs = reinterpret_cast<const __half2*>(t.scales);

  uint32_t rank[2] = {0U, 0U};
  uint32_t planes[2] = {0U, 0U};
  if (active) {
#pragma unroll
    for (uint32_t r = 0; r < 2U; ++r) {
      rank[r] = rank_at(t, rows[r] * tiles_per_row + tile_begin, c);
      planes[r] = planes_of(meta, t.allocation_map_bytes, t.terminal_map_value,
                            rows[r] * tiles_per_row + tile_begin);
    }
  }
  // Group-0 masks of the straddling steps' registers: steps 2, 3 and 6.
  uint32_t mask[3][2];
#pragma unroll
  for (uint32_t h = 0; h < 2U; ++h) {
    mask[0][h] = group0_mask(4U + h, c);
    mask[1][h] = group0_mask(6U + h, c);
    mask[2][h] = group0_mask(12U + h, c);
  }

  float out[2][4];
#pragma unroll
  for (uint32_t n = 0; n < 2U; ++n) {
#pragma unroll
    for (uint32_t e = 0; e < 4U; ++e) out[n][e] = 0.0f;
  }

  build_slots(stage);
  float4 x[4];
  load_activation(x, act, tile_begin, m, k);
  for (uint32_t tile = tile_begin; tile < tile_end; ++tile) {
    // This tile's payload words, in flight while the activations are staged:
    // lane c's words c, c + 4, c + 8 and 12 of every plane-tile of both rows.
    uint32_t held[2][3][4];
#pragma unroll
    for (uint32_t r = 0; r < 2U; ++r) {
#pragma unroll
      for (uint32_t p = 0; p < 3U; ++p) {
        const uint32_t* plane_words = words + static_cast<size_t>(rank[r] + p) * 13U;
#pragma unroll
        for (uint32_t j = 0; j < 4U; ++j) {
          held[r][p][j] = active && p < planes[r] ? __ldg(plane_words + (j < 3U ? c + 4U * j : 12U)) : 0U;
        }
      }
    }
    if (tile == tile_begin) __syncthreads();  // the slot table
    quantize(stage, x, staged);
    __syncthreads();
    pack(stage, staged);
    __syncthreads();
    if (tile + 1U < tile_end) load_activation(x, act, tile + 1U, m, k);

    if (active) {
      uint32_t most = planes[0] > planes[1] ? planes[0] : planes[1];
      most = __reduce_max_sync(0xFFFFFFFFU, most);
#pragma unroll
      for (uint32_t p = 0; p < 3U; ++p) {
        if (p >= most) break;
        // Both rows' sixteen digit registers for plane p; a row without plane p
        // gets digit 1 (trit 0) everywhere, which the group sums cancel.
        uint32_t w[2][16];
#pragma unroll
        for (uint32_t r = 0; r < 2U; ++r) {
          if (p < planes[r]) {
            uint32_t q[4];
            digits_word(held[r][p][0], q, w[r][12]);
            w[r][0] = q[0];
            w[r][1] = q[1];
            w[r][2] = q[2];
            w[r][3] = q[3];
            digits_word(held[r][p][1], q, w[r][13]);
            w[r][4] = q[0];
            w[r][5] = q[1];
            w[r][6] = q[2];
            w[r][7] = q[3];
            digits_word(held[r][p][2], q, w[r][14]);
            w[r][8] = q[0];
            w[r][9] = q[1];
            w[r][10] = q[2];
            w[r][11] = q[3];
            w[r][15] = digits_tail(held[r][p][3], c);
          } else {
#pragma unroll
            for (uint32_t j = 0; j < 16U; ++j) w[r][j] = 0x01010101U;
          }
        }
        int acc[2][2][4];  // [group][n tile][element]
#pragma unroll
        for (uint32_t grp = 0; grp < 2U; ++grp) {
#pragma unroll
          for (uint32_t n = 0; n < 2U; ++n) {
#pragma unroll
            for (uint32_t e = 0; e < 4U; ++e) acc[grp][n][e] = 0;
          }
        }
#pragma unroll
        for (uint32_t limb = 0; limb < 3U; ++limb) {
          if (limb > 0U) {
#pragma unroll
            for (uint32_t grp = 0; grp < 2U; ++grp) {
#pragma unroll
              for (uint32_t n = 0; n < 2U; ++n) {
                if (n >= n_tiles) break;
#pragma unroll
                for (uint32_t e = 0; e < 4U; ++e) acc[grp][n][e] <<= 8;
              }
            }
          }
          const int8_t* base = stage.limb[limb] + g * kLimbStride + c * 8U;
#pragma unroll
          for (uint32_t s = 0; s < 8U; ++s) {
            const uint32_t a0 = w[0][2U * s];
            const uint32_t a1 = w[1][2U * s];
            const uint32_t a2 = w[0][2U * s + 1U];
            const uint32_t a3 = w[1][2U * s + 1U];
#pragma unroll
            for (uint32_t n = 0; n < 2U; ++n) {
              if (n >= n_tiles) break;
              const uint2 b = *reinterpret_cast<const uint2*>(base + n * 8U * kLimbStride + s * 32U);
              if (s < 2U) {
                imma16832(acc[0][n], a0, a1, a2, a3, b.x, b.y);
              } else if (s == 4U || s == 5U || s == 7U) {
                imma16832(acc[1][n], a0, a1, a2, a3, b.x, b.y);
              } else {
                const uint32_t which = s == 2U ? 0U : (s == 3U ? 1U : 2U);
                const uint32_t m0 = mask[which][0];
                const uint32_t m1 = mask[which][1];
                imma16832(acc[0][n], a0 & m0, a1 & m0, a2 & m1, a3 & m1, b.x, b.y);
                imma16832(acc[1][n], a0 & ~m0, a1 & ~m0, a2 & ~m1, a3 & ~m1, b.x, b.y);
              }
            }
          }
        }
        // Fold: (sum of digit * x - sum of x) * weight scale * 2^-E, group 0 then 1.
        float2 ws[2];
#pragma unroll
        for (uint32_t r = 0; r < 2U; ++r) {
          ws[r] = p < planes[r] ? __half22float2(scale_pairs[rank[r] + p]) : make_float2(0.0f, 0.0f);
        }
#pragma unroll
        for (uint32_t n = 0; n < 2U; ++n) {
          if (n >= n_tiles) break;
#pragma unroll
          for (uint32_t e = 0; e < 4U; ++e) {
            const uint32_t act_row = n * 8U + 2U * c + (e & 1U);
            const float2 w_scale = ws[e < 2U ? 0 : 1];
            out[n][e] = fmaf(static_cast<float>(acc[0][n][e] - stage.sum[act_row][0]),
                             w_scale.x * stage.scale[act_row][0], out[n][e]);
            out[n][e] = fmaf(static_cast<float>(acc[1][n][e] - stage.sum[act_row][1]),
                             w_scale.y * stage.scale[act_row][1], out[n][e]);
          }
        }
      }
#pragma unroll
      for (uint32_t r = 0; r < 2U; ++r) {
        rank[r] += planes[r];
        planes[r] = tile + 1U < tile_end
                        ? planes_of(meta, t.allocation_map_bytes, t.terminal_map_value,
                                    rows[r] * tiles_per_row + tile + 1U)
                        : 0U;
      }
    }
    __syncthreads();
  }
  if (!active) return;

#pragma unroll
  for (uint32_t n = 0; n < 2U; ++n) {
    if (n >= n_tiles) break;
#pragma unroll
    for (uint32_t e = 0; e < 4U; ++e) {
      const uint32_t act_row = n * 8U + 2U * c + (e & 1U);
      if (act_row >= m) continue;
      const uint32_t row = rows[e < 2U ? 0 : 1];
      if (splits == 1U) {
        reinterpret_cast<float*>(t.output)[static_cast<size_t>(act_row) * t.rows + row] = out[n][e];
      } else {
        partial[(static_cast<size_t>(split) * m + act_row) * total_rows + t.first_row + row] =
            out[n][e];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Small-m GEMM on the int8 tensor cores, version 2 (`TRITIUM_SALT_MMA_SMALL=imma2`).
//
// The arithmetic is `salt_v2_imma_rows16_f32`'s exactly: the same activation
// quantization and limbs, the same exact int32 sums per plane, scale group and
// row, and the same f32 fold in the same order, so the outputs are bit-identical
// to it. What moves is where the work happens:
//
// * `salt_v2_imma2_split_act` quantizes and splits the activations once per
//   launch, not once per block and tile, and writes each tile's three limbs
//   already in MMA B-fragment order (a lane's eight bytes of a k32 step next to
//   its neighbours') beside each row's group sums and scales. The GEMM loads the
//   fragments straight from global memory; every block reads the same few KB per
//   tile, so they stay in L1/L2. It has no shared memory and no barriers, so its
//   warps never wait for each other.
// * The scale-group split moves to the activations. Three of the eight k32 steps
//   mix the two 128-column groups across lanes; the split writes each of them
//   twice, once per group with the other group's columns zeroed, and the GEMM
//   issues that step's MMA once per group on unmasked weights. (v1 masks the
//   weights and, short of registers, rebuilds the masks on every step and limb.)
// * One instantiation per n-tile count, so there are no runtime n-tile branches
//   and m <= 8 issues no predicated-off MMAs.
//
// **K permutation.** Quad lane c owns words c, c + 4 and c + 8 of each plane-tile
// and trits 240 + 4c .. 240 + 4c + 3 of word 12 (the tail), as in v1, but orders
// its sixteen 4-trit registers so that the k32 steps take
//   step 0: digits 0-3 of bytes 0, 1 of word c    step 1: bytes 2, 3 of word c
//   step 2: digit 4 of word c | of word c + 4     step 3: bytes 0, 1 of word c + 4
//   step 4: bytes 2, 3 of word c + 4              step 5: bytes 0, 1 of word c + 8
//   step 6: bytes 2, 3 of word c + 8              step 7: digit 4 of word c + 8 | tail
// (the first register of a step fills k slots 4c .. 4c + 3, the second
// 16 + 4c ..). Steps 0-1 lie in scale group 0 on every lane, steps 5-7 in group 1,
// and steps 2-4 mix them. `column` below is the map the split writes by.
//
// That is v1's count: five group-pure steps and three mixed, eleven MMAs per limb
// and n-tile. The order only makes the mixed steps contiguous. Eleven is the floor
// for this word ownership: lanes 0 and 1 hold 40 group-0 columns each, so at least
// five steps touch group 0, and lane 3 holds 44 group-1 columns, so at least six
// touch group 1; 5 + 6 touches over 8 steps leave at least three steps mixed.
// Fewer MMAs would need a different word-to-lane ownership.
namespace salt_imma2 {

constexpr uint32_t kTile = 256;
// Fragment slots per (tile, n-tile, limb): steps 0 and 1 (group 0), steps 2, 3
// and 4 once per group, steps 5, 6 and 7 (group 1).
constexpr uint32_t kSlots = 11;
// A slot is 256 bytes, 8 per lane. Slots 2q and 2q + 1 (q < 5) interleave per
// lane, 16 bytes each, so one 128-bit load fetches both; slot 10 follows alone.
constexpr uint32_t kLimbWords = kSlots * 64U;  // 2816 bytes
constexpr uint32_t kMaxNTiles = 2;
constexpr uint32_t kTileWords = kMaxNTiles * 3U * kLimbWords;  // 16896 bytes per tile
// Per (tile, n-tile): eight rows of {sum of group 0, sum of group 1, 2^-E0, 2^-E1}.
constexpr uint32_t kMetaRows = kMaxNTiles * 8U;
// A B3 word whose every digit is 1 (trit 0): the stand-in for a missing plane,
// which the group sums then cancel, as v1's digit-1 registers do.
constexpr uint32_t kZeroTritWord = 0x79797979U;

// The k32 step and scale group of fragment slot `slot`.
__host__ __device__ constexpr uint32_t slot_step(uint32_t slot) {
  return slot < 2U ? slot : (slot < 8U ? 2U + (slot - 2U) / 2U : slot - 3U);
}
__host__ __device__ constexpr uint32_t slot_group(uint32_t slot) {
  return slot < 2U ? 0U : (slot < 8U ? (slot - 2U) & 1U : 1U);
}

// Column (0..255 within the tile) of slot `i` of register `half` of k32 step
// `step` on quad lane `c`.
__host__ __device__ constexpr uint32_t column(uint32_t step, uint32_t c, uint32_t half, uint32_t i) {
  if (step == 2U || (step == 7U && half == 0U)) {
    // Digit 4 of byte i of word c + 4 * slot.
    const uint32_t slot = step == 2U ? half : 2U;
    return 20U * (c + 4U * slot) + 5U * i + 4U;
  }
  if (step == 7U) return 240U + 4U * c + i;  // the tail
  const uint32_t slot = step < 2U ? 0U : (step < 5U ? 1U : 2U);
  const uint32_t first = (step == 0U || step == 3U || step == 5U) ? 0U : 2U;
  return 20U * (c + 4U * slot) + 5U * (first + half) + i;
}

// A row's sixteen digit registers in step order (2s, 2s + 1) from its words
// c, c + 4, c + 8 and 12.
__device__ __forceinline__ void decode_row(const uint32_t (&w)[4], uint32_t c, uint32_t (&a)[16]) {
  uint32_t q[4];
  uint32_t d0, d1, d2;
  salt_imma::digits_word(w[0], q, d0);
  a[0] = q[0];
  a[1] = q[1];
  a[2] = q[2];
  a[3] = q[3];
  salt_imma::digits_word(w[1], q, d1);
  a[4] = d0;
  a[5] = d1;
  a[6] = q[0];
  a[7] = q[1];
  a[8] = q[2];
  a[9] = q[3];
  salt_imma::digits_word(w[2], q, d2);
  a[10] = q[0];
  a[11] = q[1];
  a[12] = q[2];
  a[13] = q[3];
  a[14] = d2;
  a[15] = salt_imma::digits_tail(w[3], c);
}

// Plane `p`'s words c, c + 4, c + 8 and 12 for both rows (a digit-1 stand-in
// where a row has fewer planes).
__device__ __forceinline__ void plane_words(uint32_t (&w)[2][4],
                                            const uint32_t* __restrict__ words,
                                            const uint32_t (&rank)[2],
                                            const uint32_t (&planes)[2],
                                            uint32_t p,
                                            uint32_t c) {
#pragma unroll
  for (uint32_t r = 0; r < 2U; ++r) {
    const uint32_t* plane = words + static_cast<size_t>(rank[r] + p) * 13U;
#pragma unroll
    for (uint32_t j = 0; j < 4U; ++j) {
      w[r][j] = p < planes[r] ? __ldg(plane + (j < 3U ? c + 4U * j : 12U)) : kZeroTritWord;
    }
  }
}

__device__ __forceinline__ int shift8(int x) {
  return static_cast<int>(static_cast<uint32_t>(x) << 8U);
}

// One plane of one tile: decode both rows, run every n-tile's three limbs and
// fold them into `out` in v1's order (n-tile, element, group 0 then group 1).
template <uint32_t NT>
__device__ __forceinline__ void plane(float (&out)[NT][4],
                                      const uint32_t (&w)[2][4],
                                      float2 scale0,
                                      float2 scale1,
                                      const uint32_t* __restrict__ tile_frags,
                                      const uint4* __restrict__ tile_meta,
                                      uint32_t lane,
                                      uint32_t c) {
  uint32_t a0[16];
  uint32_t a1[16];
  decode_row(w[0], c, a0);
  decode_row(w[1], c, a1);
#pragma unroll
  for (uint32_t n = 0; n < NT; ++n) {
    int acc[2][4];
#pragma unroll
    for (uint32_t grp = 0; grp < 2U; ++grp) {
#pragma unroll
      for (uint32_t e = 0; e < 4U; ++e) acc[grp][e] = 0;
    }
#pragma unroll
    for (uint32_t limb = 0; limb < 3U; ++limb) {
      if (limb > 0U) {
#pragma unroll
        for (uint32_t grp = 0; grp < 2U; ++grp) {
#pragma unroll
          for (uint32_t e = 0; e < 4U; ++e) acc[grp][e] = shift8(acc[grp][e]);
        }
      }
      const uint32_t* base = tile_frags + (n * 3U + limb) * kLimbWords;
      uint4 pair[5];
#pragma unroll
      for (uint32_t q = 0; q < 5U; ++q) pair[q] = __ldg(reinterpret_cast<const uint4*>(base) + q * 32U + lane);
      const uint2 last = __ldg(reinterpret_cast<const uint2*>(base + 640U) + lane);
#pragma unroll
      for (uint32_t slot = 0; slot < kSlots; ++slot) {
        const uint32_t s = slot_step(slot);
        const uint32_t b0 = slot == 10U ? last.x : ((slot & 1U) ? pair[slot >> 1U].z : pair[slot >> 1U].x);
        const uint32_t b1 = slot == 10U ? last.y : ((slot & 1U) ? pair[slot >> 1U].w : pair[slot >> 1U].y);
        salt_imma::imma16832(acc[slot_group(slot)], a0[2U * s], a1[2U * s], a0[2U * s + 1U],
                             a1[2U * s + 1U], b0, b1);
      }
    }
    // Rows 2c and 2c + 1 of this n-tile: c0, c2 are row 2c, c1, c3 row 2c + 1.
    const uint4 even = __ldg(tile_meta + n * 8U + 2U * c);
    const uint4 odd = __ldg(tile_meta + n * 8U + 2U * c + 1U);
#pragma unroll
    for (uint32_t e = 0; e < 4U; ++e) {
      const uint4 row = (e & 1U) ? odd : even;
      const float2 w_scale = e < 2U ? scale0 : scale1;
      out[n][e] = fmaf(static_cast<float>(acc[0][e] - static_cast<int>(row.x)),
                       w_scale.x * __uint_as_float(row.z), out[n][e]);
      out[n][e] = fmaf(static_cast<float>(acc[1][e] - static_cast<int>(row.y)),
                       w_scale.y * __uint_as_float(row.w), out[n][e]);
    }
  }
}

// The GEMM body for 8 * NT activation rows. Same grid, warp-to-row map, K-splits
// and output contract as `salt_v2_imma_rows16_f32`.
template <uint32_t NT>
__device__ __forceinline__ void rows(const uint32_t* __restrict__ frags,
                                     const uint4* __restrict__ meta,
                                     const salt_mma::Tensor* __restrict__ tensors,
                                     uint32_t tensor_count,
                                     uint32_t total_rows,
                                     uint32_t k,
                                     uint32_t m,
                                     float* __restrict__ partial) {
  const uint32_t tiles_per_row = k / kTile;
  const uint32_t split = blockIdx.y;
  const uint32_t splits = gridDim.y;
  const uint32_t tile_begin = tiles_per_row * split / splits;
  const uint32_t tile_end = tiles_per_row * (split + 1U) / splits;

  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t g = lane >> 2U;
  const uint32_t c = lane & 3U;
  const uint32_t first_fused = (blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U)) * 16U;
  // No barriers, so a warp past the last row has nothing to take part in.
  if (first_fused >= total_rows) return;

  uint32_t index = 0U;
  while (index + 1U < tensor_count && first_fused >= tensors[index + 1U].first_row) ++index;
  const salt_mma::Tensor t = tensors[index];
  const uint32_t row0 = first_fused - t.first_row + g;
  const uint32_t rows_of[2] = {row0, row0 + 8U};
  const unsigned char* index_meta = reinterpret_cast<const unsigned char*>(t.index_metadata);
  const uint32_t* words = reinterpret_cast<const uint32_t*>(t.payload);
  const __half2* scale_pairs = reinterpret_cast<const __half2*>(t.scales);

  uint32_t rank[2];
  uint32_t planes[2];
#pragma unroll
  for (uint32_t r = 0; r < 2U; ++r) {
    rank[r] = salt_mma::rank_at(t, rows_of[r] * tiles_per_row + tile_begin, c);
    planes[r] = tile_begin < tile_end
                    ? salt_mma::planes_of(index_meta, t.allocation_map_bytes, t.terminal_map_value,
                                          rows_of[r] * tiles_per_row + tile_begin)
                    : 0U;
  }

  float out[NT][4];
#pragma unroll
  for (uint32_t n = 0; n < NT; ++n) {
#pragma unroll
    for (uint32_t e = 0; e < 4U; ++e) out[n][e] = 0.0f;
  }

  // Plane 0's words run one tile ahead; further planes load when needed.
  uint32_t held[2][4];
  plane_words(held, words, rank, planes, 0U, c);
  for (uint32_t tile = tile_begin; tile < tile_end; ++tile) {
    uint32_t next_rank[2];
    uint32_t next_planes[2];
#pragma unroll
    for (uint32_t r = 0; r < 2U; ++r) {
      next_rank[r] = rank[r] + planes[r];
      next_planes[r] = tile + 1U < tile_end
                           ? salt_mma::planes_of(index_meta, t.allocation_map_bytes, t.terminal_map_value,
                                                 rows_of[r] * tiles_per_row + tile + 1U)
                           : 0U;
    }
    uint32_t next_held[2][4];
    plane_words(next_held, words, next_rank, next_planes, 0U, c);

    const uint32_t* tile_frags = frags + static_cast<size_t>(tile) * kTileWords;
    const uint4* tile_meta = meta + static_cast<size_t>(tile) * kMetaRows;
    const uint32_t most = __reduce_max_sync(0xFFFFFFFFU, planes[0] > planes[1] ? planes[0] : planes[1]);
    for (uint32_t p = 0; p < most; ++p) {
      uint32_t w[2][4];
      if (p == 0U) {
#pragma unroll
        for (uint32_t r = 0; r < 2U; ++r) {
#pragma unroll
          for (uint32_t j = 0; j < 4U; ++j) w[r][j] = held[r][j];
        }
      } else {
        plane_words(w, words, rank, planes, p, c);
      }
      const float2 scale0 =
          p < planes[0] ? __half22float2(scale_pairs[rank[0] + p]) : make_float2(0.0f, 0.0f);
      const float2 scale1 =
          p < planes[1] ? __half22float2(scale_pairs[rank[1] + p]) : make_float2(0.0f, 0.0f);
      plane<NT>(out, w, scale0, scale1, tile_frags, tile_meta, lane, c);
    }
#pragma unroll
    for (uint32_t r = 0; r < 2U; ++r) {
      rank[r] = next_rank[r];
      planes[r] = next_planes[r];
#pragma unroll
      for (uint32_t j = 0; j < 4U; ++j) held[r][j] = next_held[r][j];
    }
  }

#pragma unroll
  for (uint32_t n = 0; n < NT; ++n) {
#pragma unroll
    for (uint32_t e = 0; e < 4U; ++e) {
      const uint32_t act_row = n * 8U + 2U * c + (e & 1U);
      if (act_row >= m) continue;
      const uint32_t row = rows_of[e < 2U ? 0 : 1];
      if (splits == 1U) {
        reinterpret_cast<float*>(t.output)[static_cast<size_t>(act_row) * t.rows + row] = out[n][e];
      } else {
        partial[(static_cast<size_t>(split) * m + act_row) * total_rows + t.first_row + row] =
            out[n][e];
      }
    }
  }
}

}  // namespace salt_imma2

// Quantize and split up to 16 activation rows for the v2 GEMM, one block per
// (tile, n-tile of eight rows), one warp per row. The quantization is v1's
// (`salt_imma::quantize`): per row and 128-column group, 2^E brings the peak into
// [2^21, 2^22) and each value rounds to an integer; the limbs are v1's `pack`.
// Writes every row of the n-tile, zeros past `m`, so the GEMM never reads stale
// fragments.
extern "C" __global__ void __launch_bounds__(256)
    salt_v2_imma2_split_act(const float* __restrict__ act,
                            uint32_t* __restrict__ frags,
                            uint4* __restrict__ meta,
                            uint32_t m,
                            uint32_t k) {
  using namespace salt_imma2;
  __shared__ int values[8][kTile];
  const uint32_t tile = blockIdx.x;
  const uint32_t n = blockIdx.y;
  const uint32_t g = threadIdx.x >> 5U;
  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t row = n * 8U + g;

  float4 x[2] = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
  if (row < m) {
    const float4* from =
        reinterpret_cast<const float4*>(act + static_cast<size_t>(row) * k + static_cast<size_t>(tile) * kTile);
    x[0] = __ldg(from + lane);
    x[1] = __ldg(from + 32U + lane);
  }
  int sum[2];
  float down[2];
#pragma unroll
  for (uint32_t grp = 0; grp < 2U; ++grp) {
    const float v[4] = {x[grp].x, x[grp].y, x[grp].z, x[grp].w};
    // The group's peak magnitude as float bits; inf and NaN (exponent 255) also
    // mark the group not finite.
    uint32_t peak = 0U;
#pragma unroll
    for (uint32_t j = 0; j < 4U; ++j) peak = max(peak, __float_as_uint(v[j]) & 0x7FFFFFFFU);
    peak = __reduce_max_sync(0xFFFFFFFFU, peak);
    int e = 148 - static_cast<int>(peak >> 23U);
    e = e > 126 ? 126 : e;
    const float up = __int_as_float((127 + e) << 23);
    down[grp] = peak < 0x7F800000U ? __int_as_float((127 - e) << 23) : __int_as_float(0x7FC00000);
    int partial_sum = 0;
#pragma unroll
    for (uint32_t j = 0; j < 4U; ++j) {
      const int q = __float_as_int(fmaf(v[j], up, 12582912.0f)) - 0x4B400000;
      values[g][grp * 128U + 4U * lane + j] = q;
      partial_sum += q;
    }
    sum[grp] = __reduce_add_sync(0xFFFFFFFFU, partial_sum);
  }
  __syncwarp();

  uint32_t* tile_frags = frags + static_cast<size_t>(tile) * kTileWords + n * 3U * kLimbWords;
  // Lane pair (slot, c): the eight bytes GEMM lane 4g + c loads for `slot`.
  for (uint32_t q = lane; q < kSlots * 4U; q += 32U) {
    const uint32_t slot = q >> 2U;
    const uint32_t c = q & 3U;
    const uint32_t step = slot_step(slot);
    const uint32_t grp = slot_group(slot);
    uint32_t limb[2][3];
#pragma unroll
    for (uint32_t half = 0; half < 2U; ++half) {
      int v[4];
      int mid[4];
      int top[4];
#pragma unroll
      for (uint32_t i = 0; i < 4U; ++i) {
        const uint32_t col = column(step, c, half, i);
        v[i] = (col >> 7U) == grp ? values[g][col] : 0;
        // x = top * 2^16 + byte(mid) * 2^8 + byte(x), every limb in [-128, 127].
        mid[i] = (v[i] + 128) >> 8;
        top[i] = (mid[i] + 128) >> 8;
      }
      limb[half][0] = __byte_perm(__byte_perm(top[0], top[1], 0x0040U), __byte_perm(top[2], top[3], 0x0040U), 0x5410U);
      limb[half][1] = __byte_perm(__byte_perm(mid[0], mid[1], 0x0040U), __byte_perm(mid[2], mid[3], 0x0040U), 0x5410U);
      limb[half][2] = __byte_perm(__byte_perm(v[0], v[1], 0x0040U), __byte_perm(v[2], v[3], 0x0040U), 0x5410U);
    }
    const uint32_t reader = g * 4U + c;
#pragma unroll
    for (uint32_t l = 0; l < 3U; ++l) {
      uint32_t* base = tile_frags + l * kLimbWords;
      uint32_t* at = slot < 10U ? base + (slot >> 1U) * 128U + reader * 4U + (slot & 1U) * 2U
                                : base + 640U + reader * 2U;
      *reinterpret_cast<uint2*>(at) = make_uint2(limb[0][l], limb[1][l]);
    }
  }
  if (lane == 0U) {
    meta[(static_cast<size_t>(tile) * kMaxNTiles + n) * 8U + g] =
        make_uint4(static_cast<uint32_t>(sum[0]), static_cast<uint32_t>(sum[1]),
                   __float_as_uint(down[0]), __float_as_uint(down[1]));
  }
}

// The v2 GEMM for m <= 8 (one n-tile) and m <= 16 (two). `frags`/`meta` are
// `salt_v2_imma2_split_act`'s output for the same activation. Two blocks per SM,
// as v1: both rows' sixteen digit registers, the accumulators, one limb's eleven
// B fragments and the next tile's prefetched words do not fit the 80 registers
// that three blocks would leave (ptxas for sm_89 spills 232-468 bytes, in the
// plane loop). At two, both use 128 and only rows16 spills, 24 bytes outside
// the loops.
extern "C" __global__ void __launch_bounds__(256, 2)
    salt_v2_imma2_rows8_f32(const uint32_t* __restrict__ frags,
                            const uint4* __restrict__ meta,
                            const salt_mma::Tensor* __restrict__ tensors,
                            uint32_t tensor_count,
                            uint32_t total_rows,
                            uint32_t k,
                            uint32_t m,
                            float* __restrict__ partial) {
  salt_imma2::rows<1U>(frags, meta, tensors, tensor_count, total_rows, k, m, partial);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    salt_v2_imma2_rows16_f32(const uint32_t* __restrict__ frags,
                             const uint4* __restrict__ meta,
                             const salt_mma::Tensor* __restrict__ tensors,
                             uint32_t tensor_count,
                             uint32_t total_rows,
                             uint32_t k,
                             uint32_t m,
                             float* __restrict__ partial) {
  salt_imma2::rows<2U>(frags, meta, tensors, tensor_count, total_rows, k, m, partial);
}

// Sum K-split partials in split order and scatter into each tensor's output.
extern "C" __global__ void salt_v2_mma_reduce(const float* __restrict__ partial,
                                              const salt_mma::Tensor* __restrict__ tensors,
                                              uint32_t tensor_count,
                                              uint32_t total_rows,
                                              uint32_t m,
                                              uint32_t splits) {
  const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<uint64_t>(m) * total_rows) return;
  const uint32_t act_row = static_cast<uint32_t>(index / total_rows);
  const uint32_t fused = static_cast<uint32_t>(index % total_rows);
  float sum = 0.0f;
  for (uint32_t s = 0; s < splits; ++s) {
    sum += partial[(static_cast<size_t>(s) * m + act_row) * total_rows + fused];
  }
  uint32_t t = 0U;
  while (t + 1U < tensor_count && fused >= tensors[t + 1U].first_row) ++t;
  const salt_mma::Tensor tensor = tensors[t];
  reinterpret_cast<float*>(tensor.output)[static_cast<size_t>(act_row) * tensor.rows + fused -
                                          tensor.first_row] = sum;
}
