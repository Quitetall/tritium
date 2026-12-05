// Qwen4-MoE resident decode kernels: hyper-connections, bf16 dense projections,
// the per-layer n-gram embedding (PLE), the sigmoid-gated DeltaNet norm and the
// MoE combine with the shared expert stacked as one more expert slot.
//
// Everything else a Qwen4 decode step runs is shared with the Qwen3.5 executor
// (`qwen35_decode.cu`: DeltaNet conv/prep, attention, argmax; `qwen35_deltanet.cu`:
// the recurrence; `salt_v2.cu`: the ternary row-stream GEMVs; `qwen4_moe.cu`:
// routing and the expert SwiGLU).
//
// Fast tier, like the kernels it sits beside: tree reductions and CUDA `expf`, so
// results are close to the host reference (`tritium-nn`'s `Qwen4MoeTextRunner`),
// not bit-identical. Nothing here depends on the decode position, so a whole step
// can be captured once into a CUDA graph and replayed.

#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xFFFFFFFFU, value, offset);
  }
  return value;
}

// Block-wide sum; `scratch` holds one float per warp. Every thread gets the total.
__device__ __forceinline__ float block_sum(float value, float* scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = (blockDim.x + 31) >> 5;
  value = warp_sum(value);
  __syncthreads();
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  float total = 0.0f;
  for (int index = 0; index < warps; ++index) total += scratch[index];
  return total;
}

__device__ __forceinline__ float sigmoidf(float value) { return 1.0f / (1.0f + expf(-value)); }

__device__ __forceinline__ float siluf(float value) { return value / (1.0f + expf(-value)); }

__device__ __forceinline__ float bf16_lo(uint32_t pair) { return __uint_as_float(pair << 16); }

__device__ __forceinline__ float bf16_hi(uint32_t pair) {
  return __uint_as_float(pair & 0xFFFF0000U);
}

// Eight bf16 weights (one 16-byte load) dotted with eight activations.
__device__ __forceinline__ float dot8(uint4 w, const float* x, float acc) {
  const float4 a = *reinterpret_cast<const float4*>(x);
  const float4 b = *reinterpret_cast<const float4*>(x + 4);
  acc = fmaf(bf16_lo(w.x), a.x, acc);
  acc = fmaf(bf16_hi(w.x), a.y, acc);
  acc = fmaf(bf16_lo(w.y), a.z, acc);
  acc = fmaf(bf16_hi(w.y), a.w, acc);
  acc = fmaf(bf16_lo(w.z), b.x, acc);
  acc = fmaf(bf16_hi(w.z), b.y, acc);
  acc = fmaf(bf16_lo(w.w), b.z, acc);
  acc = fmaf(bf16_hi(w.w), b.w, acc);
  return acc;
}

// Output epilogues of the dense GEMV.
constexpr int kEpilogueNone = 0;
// Hyper-connection input mixer: rows < split are the low-rank down projection,
// `silu(v / C)`; the rest are block-inject logits, `2 * sigmoid(v / C)`.
constexpr int kEpilogueHyper = 1;

__device__ __forceinline__ float epilogue(float value, int mode, int row, int split, float inv_c) {
  if (mode == kEpilogueHyper) {
    const float scaled = value * inv_c;
    return row < split ? siluf(scaled) : 2.0f * sigmoidf(scaled);
  }
  return value;
}


// Where row `row` of activation row `act` of a GEMV output goes: rows below
// `out_split` fill an `[m, out_split]` block at the start of `output`, the rest an
// `[m, rows - out_split]` block at element `out_second`. With `out_split == rows`
// the output is one `[m, rows]` block (at m = 1, `output[row]`).
__device__ __forceinline__ size_t out_index(int row, int act, int rows, int out_split,
                                            size_t out_second) {
  return row < out_split
             ? static_cast<size_t>(act) * out_split + row
             : out_second + static_cast<size_t>(act) * (rows - out_split) + (row - out_split);
}

// Every per-token body below is shared by the decode kernel (one token) and its
// `_rows` twin (a prompt chunk), so a batched row computes exactly what the
// single-token launch computes on that row.

// One warp's share of a hidden lane of the hyper-connection up projection and
// stream combine (see `q4r_hc_up_combine`); lane 0's return value is the lane.
template <bool STREAMING>
__device__ __forceinline__ float up_combine_lane(const uint16_t* __restrict__ weight_up,
                                                 const float* __restrict__ low,
                                                 const float* __restrict__ normed,
                                                 int lane_index,
                                                 int hidden,
                                                 int streams,
                                                 int lowrank) {
  const int lane = threadIdx.x & 31;
  const int chunks = lowrank >> 3;
  float total = 0.0f;
  for (int stream = 0; stream < streams; ++stream) {
    const int row = stream * hidden + lane_index;
    const uint4* w = reinterpret_cast<const uint4*>(weight_up + static_cast<size_t>(row) * lowrank);
    float acc = 0.0f;
    for (int chunk = lane; chunk < chunks; chunk += 32) {
      acc = dot8(STREAMING ? __ldcs(w + chunk) : __ldg(w + chunk), low + chunk * 8, acc);
    }
    acc = warp_sum(acc);
    total += sigmoidf(acc) * normed[row];
  }
  return total / static_cast<float>(streams);
}

// Chunks of eight lanes a warp lane covers in a hyper-connection stream dot:
// lane `l` takes chunks l, l + 32, ...; `hidden / 256` of them, at most this many.
constexpr int kHcChunks = 8;

// The per-stream pass of a hyper-connection, by a 256-thread block over stream
// j: thread `tid` owns lanes [8 tid, 8 tid + 8) (hidden <= 2048). Computes
//   x' = x (mode 0) | x + w_j y (add) and xn = x' (1 + norm_j) into `xn`,
// sums x'^2 (each thread's chain, then `block_sum`) and returns the stream's
// inv = rsqrt(mean + eps). With `state_out`, also stores x' there and
// n_j = x' inv (1 + norm_j) in `normed`. The decode mixer and the prompt-row
// prep both run this, so their stream norms agree bit for bit.
__device__ __forceinline__ float hc_stream_block(const float* x,
                                                 const float* __restrict__ y,
                                                 float inject,
                                                 int add,
                                                 const float* __restrict__ nw,
                                                 float* xn,
                                                 float* state_out,
                                                 float* __restrict__ normed,
                                                 int hidden,
                                                 float eps,
                                                 float* scratch) {
  const int base = threadIdx.x * 8;
  const bool owner = base < hidden;
  float v[8];
  float ns[8];
  float squares = 0.0f;
  if (owner) {
    const float4 x0 = *reinterpret_cast<const float4*>(x + base);
    const float4 x1 = *reinterpret_cast<const float4*>(x + base + 4);
    float4 y0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 y1 = y0;
    if (add) {
      y0 = *reinterpret_cast<const float4*>(y + base);
      y1 = *reinterpret_cast<const float4*>(y + base + 4);
    }
    const float4 n0 = *reinterpret_cast<const float4*>(nw + base);
    const float4 n1 = *reinterpret_cast<const float4*>(nw + base + 4);
    const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const float ys[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
    const float nn[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      v[e] = add ? fmaf(ys[e], inject, xs[e]) : xs[e];
      ns[e] = 1.0f + nn[e];
      squares = fmaf(v[e], v[e], squares);
    }
    float out[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) out[e] = v[e] * ns[e];
    *reinterpret_cast<float4*>(xn + base) = make_float4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<float4*>(xn + base + 4) = make_float4(out[4], out[5], out[6], out[7]);
  }
  const float inverse =
      rsqrtf(block_sum(squares, scratch) / static_cast<float>(hidden) + eps);
  if (owner && state_out != nullptr) {
    float out[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) out[e] = v[e] * inverse * ns[e];
    *reinterpret_cast<float4*>(state_out + base) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(state_out + base + 4) = make_float4(v[4], v[5], v[6], v[7]);
    *reinterpret_cast<float4*>(normed + base) = make_float4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<float4*>(normed + base + 4) = make_float4(out[4], out[5], out[6], out[7]);
  }
  return inverse;
}

// The hyper-connection mixer's output row `row` from its C stream partials
// (summed in stream order), through the input-mixer epilogue.
__device__ __forceinline__ float hc_combine(const float* __restrict__ partial,
                                            int streams,
                                            int row,
                                            int split,
                                            float inv_c) {
  float sum = 0.0f;
  for (int stream = 0; stream < streams; ++stream) sum += partial[stream];
  return epilogue(sum, kEpilogueHyper, row, split, inv_c);
}

__device__ __forceinline__ void gated_norm_body(const float* __restrict__ core,
                                                const float* __restrict__ z,
                                                const float* __restrict__ weight,
                                                float* __restrict__ out,
                                                int head,
                                                int value_head_dim,
                                                float eps,
                                                float* scratch) {
  const int lane = threadIdx.x;
  const int index = head * value_head_dim + lane;
  const float value = lane < value_head_dim ? core[index] : 0.0f;
  const float inverse =
      rsqrtf(block_sum(value * value, scratch) / static_cast<float>(value_head_dim) + eps);
  if (lane < value_head_dim) out[index] = value * inverse * weight[lane] * sigmoidf(z[index]);
}

__device__ __forceinline__ float moe_combine_body(const float* __restrict__ expert_out,
                                                  const float* __restrict__ weights,
                                                  float gate_logit,
                                                  int column,
                                                  int hidden,
                                                  int top_k) {
  float sum = 0.0f;
  for (int rank = 0; rank < top_k; ++rank) {
    sum += weights[rank] * expert_out[static_cast<size_t>(rank) * hidden + column];
  }
  const float gate = sigmoidf(gate_logit);
  return sum + gate * expert_out[static_cast<size_t>(top_k) * hidden + column];
}

__device__ __forceinline__ void ple_gate_body(const float* __restrict__ kv,
                                              const float* __restrict__ state,
                                              const float* __restrict__ norm_key,
                                              const float* __restrict__ norm_query,
                                              const float* __restrict__ norm_conv,
                                              float* __restrict__ gated,
                                              float* __restrict__ normed,
                                              int hidden,
                                              int streams,
                                              float eps,
                                              int stream,
                                              float* scratch) {
  const size_t base = static_cast<size_t>(stream) * hidden;
  const float* key = kv + base;
  const float* value = kv + static_cast<size_t>(streams) * hidden;
  const float* x = state + base;
  float key_squares = 0.0f;
  float query_squares = 0.0f;
  float cross = 0.0f;
  float value_squares = 0.0f;
  for (int index = threadIdx.x; index < hidden; index += blockDim.x) {
    const float k = key[index];
    const float q = x[index];
    const float v = value[index];
    key_squares += k * k;
    query_squares += q * q;
    cross += k * q * (1.0f + norm_key[base + index]) * (1.0f + norm_query[base + index]);
    value_squares += v * v;
  }
  const float n = static_cast<float>(hidden);
  const float key_inverse = rsqrtf(block_sum(key_squares, scratch) / n + eps);
  const float query_inverse = rsqrtf(block_sum(query_squares, scratch) / n + eps);
  const float dot = block_sum(cross, scratch) * key_inverse * query_inverse * rsqrtf(n);
  const float magnitude = sqrtf(fmaxf(fabsf(dot), 1e-6f));
  const float signed_root = dot > 0.0f ? magnitude : (dot < 0.0f ? -magnitude : 0.0f);
  const float gate = sigmoidf(signed_root);
  const float gated_inverse =
      rsqrtf(gate * gate * block_sum(value_squares, scratch) / n + eps);
  for (int index = threadIdx.x; index < hidden; index += blockDim.x) {
    const float g = gate * value[index];
    gated[base + index] = g;
    normed[base + index] = g * gated_inverse * (1.0f + norm_conv[base + index]);
  }
}

__device__ __forceinline__ void ple_conv_body(float* __restrict__ state,
                                              const float* __restrict__ gated,
                                              const float* __restrict__ normed,
                                              float* __restrict__ conv_state,
                                              const float* __restrict__ conv_weight,
                                              int channel,
                                              int width,
                                              int kernel,
                                              int dilation) {
  const int history = (kernel - 1) * dilation;
  const float* taps = conv_weight + static_cast<size_t>(channel) * kernel;
  const float current = normed[channel];
  float acc = 0.0f;
  for (int tap = 0; tap < kernel - 1; ++tap) {
    const int row = history - (kernel - 1 - tap) * dilation;
    acc += taps[tap] * conv_state[static_cast<size_t>(row) * width + channel];
  }
  acc += taps[kernel - 1] * current;
  state[channel] += gated[channel] + siluf(acc);
  for (int row = 0; row + 1 < history; ++row) {
    conv_state[static_cast<size_t>(row) * width + channel] =
        conv_state[static_cast<size_t>(row + 1) * width + channel];
  }
  if (history > 0) conv_state[static_cast<size_t>(history - 1) * width + channel] = current;
}

// Weight rows a warp of `q4r_gemv_bf16_warp_rows` holds, and activation rows it
// applies them to.
constexpr int kWarpRowsW = 4;
constexpr int kWarpRowsA = 8;

}  // namespace

// x[j * H + i] = e[i] for every stream j: `embedding.repeat(1, 1, hc_count)`.
extern "C" __global__ void q4r_init_streams(const float* __restrict__ embedding,
                                            float* __restrict__ state,
                                            int hidden,
                                            int streams) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < hidden * streams) state[index] = embedding[index % hidden];
}

// `q4r_init_streams` for m tokens: token t's embedding is `input + t * in_stride`.
extern "C" __global__ void q4r_init_streams_rows(const float* __restrict__ input,
                                                 float* __restrict__ state,
                                                 int hidden,
                                                 int streams,
                                                 int in_stride,
                                                 int m) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t width = static_cast<size_t>(hidden) * streams;
  if (index >= width * m) return;
  const size_t t = index / width;
  const int within = static_cast<int>(index - t * width);
  state[index] = input[t * in_stride + within % hidden];
}

// x_j += w_j * y for every stream j (the hyper-connection residual update).
extern "C" __global__ void q4r_inject(float* __restrict__ state,
                                      const float* __restrict__ sublayer_out,
                                      const float* __restrict__ weights,
                                      int hidden,
                                      int streams) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < hidden * streams) state[index] += sublayer_out[index % hidden] * weights[index / hidden];
}

// `q4r_inject` for m tokens; token t's inject weights are `weights + t * w_stride`.
extern "C" __global__ void q4r_inject_rows(float* __restrict__ state,
                                           const float* __restrict__ sublayer_out,
                                           const float* __restrict__ weights,
                                           int hidden,
                                           int streams,
                                           int w_stride,
                                           int m) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t width = static_cast<size_t>(hidden) * streams;
  if (index >= width * m) return;
  const size_t t = index / width;
  const int within = static_cast<int>(index - t * width);
  state[index] += sublayer_out[t * hidden + within % hidden] * weights[t * w_stride + within / hidden];
}

// Dense bf16 GEMV, one warp per output row, eight rows per 256-thread block:
// y[row] = epilogue(sum_k W[row, k] * x[k]). `k` must be a multiple of 256 and
// `x` 16-byte aligned. Rows split into two output blocks as `out_index` says.
extern "C" __global__ void q4r_gemv_bf16_warp(const uint16_t* __restrict__ weight,
                                              const float* __restrict__ input,
                                              float* __restrict__ output,
                                              int rows,
                                              int k,
                                              int mode,
                                              int split,
                                              float inv_c,
                                              int out_split,
                                              int out_second) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const uint4* w = reinterpret_cast<const uint4*>(weight + static_cast<size_t>(row) * k);
  const int chunks = k >> 3;
  float acc = 0.0f;
#pragma unroll 4
  for (int chunk = lane; chunk < chunks; chunk += 32) {
    acc = dot8(__ldcs(w + chunk), input + chunk * 8, acc);
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    output[out_index(row, 0, rows, out_split, out_second)] = epilogue(acc, mode, row, split, inv_c);
  }
}

// `q4r_gemv_bf16_warp` for m activation rows (`in_stride` apart). A warp holds
// four weight rows and applies each 16-byte weight load to eight activation
// rows; grid (activation tiles, weight-row tiles), activation tiles fastest so
// a weight tile stays in L2 while every activation tile reads it. Each output
// is the single-row kernel's warp dot product, statement for statement.
extern "C" __global__ void q4r_gemv_bf16_warp_rows(const uint16_t* __restrict__ weight,
                                                   const float* __restrict__ input,
                                                   int in_stride,
                                                   float* __restrict__ output,
                                                   int rows,
                                                   int k,
                                                   int mode,
                                                   int split,
                                                   float inv_c,
                                                   int m,
                                                   int out_split,
                                                   int out_second) {
  const int lane = threadIdx.x & 31;
  const int row0 = (blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5)) * kWarpRowsW;
  const int act0 = blockIdx.x * kWarpRowsA;
  if (row0 >= rows || act0 >= m) return;
  const int nrows = min(kWarpRowsW, rows - row0);
  const int nacts = min(kWarpRowsA, m - act0);
  const int chunks = k >> 3;
  float acc[kWarpRowsW][kWarpRowsA];
#pragma unroll
  for (int r = 0; r < kWarpRowsW; ++r) {
#pragma unroll
    for (int a = 0; a < kWarpRowsA; ++a) acc[r][a] = 0.0f;
  }
  for (int chunk = lane; chunk < chunks; chunk += 32) {
    uint4 w[kWarpRowsW];
#pragma unroll
    for (int r = 0; r < kWarpRowsW; ++r) {
      w[r] = r < nrows ? __ldg(reinterpret_cast<const uint4*>(
                             weight + static_cast<size_t>(row0 + r) * k) + chunk)
                       : make_uint4(0U, 0U, 0U, 0U);
    }
#pragma unroll
    for (int a = 0; a < kWarpRowsA; ++a) {
      if (a >= nacts) break;
      const float* x = input + static_cast<size_t>(act0 + a) * in_stride + chunk * 8;
#pragma unroll
      for (int r = 0; r < kWarpRowsW; ++r) acc[r][a] = dot8(w[r], x, acc[r][a]);
    }
  }
#pragma unroll
  for (int r = 0; r < kWarpRowsW; ++r) {
#pragma unroll
    for (int a = 0; a < kWarpRowsA; ++a) {
      const float total = warp_sum(acc[r][a]);
      if (lane == 0 && r < nrows && a < nacts) {
        output[out_index(row0 + r, act0 + a, rows, out_split, out_second)] =
            epilogue(total, mode, row0 + r, split, inv_c);
      }
    }
  }
}


// The fused hyper-connection input, part one: the pending residual update, the
// grouped `hc_norm` and the input-mixer (low-rank down | block-inject) GEMV.
//
// Grid (rows / 8, C), 256 threads; warp w of block (g, j) owns mixer row 8g + w
// and stream j. The mixer row's dot with n_j = x'_j inv_j (1 + norm_j) is inv_j
// times its dot with xn = x'_j (1 + norm_j), so each block issues its weight
// loads, builds xn in shared memory and the stream's inv (`hc_stream_block`),
// then each warp writes
//   partial[row, j] = inv_j * sum_i W[row, j H + i] xn[i]
// x'_j is x_j (mode 0), x_j + w_j y (mode 1), or the embedding `state_in` itself
// (mode 2: stream init). Block (0, j) stores x'_j in `state_out` (never
// `state_in`: the state ping-pongs) and n_j in `normed`; `q4r_hc_up` finishes.
extern "C" __global__ void __launch_bounds__(256) q4r_hc_down(const float* __restrict__ state_in,
                                                              float* __restrict__ state_out,
                                                              const float* __restrict__ branch,
                                                              const float* __restrict__ inject_weights,
                                                              int mode,
                                                              const float* __restrict__ norm_weight,
                                                              const uint16_t* __restrict__ weight,
                                                              float* __restrict__ partial,
                                                              float* __restrict__ normed,
                                                              int rows,
                                                              int hidden,
                                                              int streams,
                                                              float eps) {
  extern __shared__ __align__(16) float xn[];
  __shared__ float scratch[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int j = blockIdx.y;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  const int per_lane = hidden >> 8;
  const size_t width = static_cast<size_t>(streams) * hidden;
  const size_t offset = static_cast<size_t>(j) * hidden;
  const bool live = row < rows;
  uint4 w[kHcChunks];
  const uint4* weight_row =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(live ? row : 0) * width + offset);
#pragma unroll
  for (int k = 0; k < kHcChunks; ++k) {
    if (k >= per_lane) break;
    w[k] = live ? __ldcs(weight_row + lane + 32 * k) : make_uint4(0U, 0U, 0U, 0U);
  }
  const int add = mode == 1 ? 1 : 0;
  const bool writer = blockIdx.x == 0;
  const float inverse = hc_stream_block(
      mode == 2 ? state_in : state_in + offset, branch, add ? inject_weights[j] : 0.0f, add,
      norm_weight + offset, xn, writer ? state_out + offset : nullptr,
      writer ? normed + offset : nullptr, hidden, eps, scratch);
  __syncthreads();
  if (!live) return;
  float dot = 0.0f;
#pragma unroll
  for (int k = 0; k < kHcChunks; ++k) {
    if (k >= per_lane) break;
    dot = dot8(w[k], xn + (lane + 32 * k) * 8, dot);
  }
  dot = warp_sum(dot);
  if (lane == 0) partial[static_cast<size_t>(row) * streams + j] = dot * inverse;
}

// The fused hyper-connection input, part two: every block sums the mixer rows'
// stream partials into the low-rank mix and inject weights (in shared memory;
// block 0 also stores them in `low_out` for the next pending update), then one
// warp per hidden lane i computes u[i] = (1 / C) sum_j sigmoid(W_up[j H + i] .
// low) n_j[i], `up_combine_lane`'s arithmetic. The warp's up weights are loaded
// before the combine when they fit in registers (lowrank 256, C <= 8).
extern "C" __global__ void __launch_bounds__(256) q4r_hc_up(const uint16_t* __restrict__ weight_up,
                                                            const float* __restrict__ partial,
                                                            float* __restrict__ low_out,
                                                            const float* __restrict__ normed,
                                                            float* __restrict__ mixed,
                                                            int rows,
                                                            int hidden,
                                                            int streams,
                                                            int lowrank,
                                                            float inv_c) {
  extern __shared__ __align__(16) float low[];
  const int lane = threadIdx.x & 31;
  const int lane_index = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const bool prefetch = lowrank == 256 && streams <= 8;
  uint4 w[8];
  if (prefetch && lane_index < hidden) {
#pragma unroll
    for (int stream = 0; stream < 8; ++stream) {
      if (stream >= streams) break;
      const size_t row = static_cast<size_t>(stream) * hidden + lane_index;
      w[stream] = __ldcs(reinterpret_cast<const uint4*>(weight_up + row * lowrank) + lane);
    }
  }
  for (int index = threadIdx.x; index < rows; index += blockDim.x) {
    const float value =
        hc_combine(partial + static_cast<size_t>(index) * streams, streams, index, lowrank, inv_c);
    low[index] = value;
    if (blockIdx.x == 0) low_out[index] = value;
  }
  __syncthreads();
  if (lane_index >= hidden) return;
  float total;
  if (prefetch) {
    total = 0.0f;
#pragma unroll
    for (int stream = 0; stream < 8; ++stream) {
      if (stream >= streams) break;
      const float acc = warp_sum(dot8(w[stream], low + lane * 8, 0.0f));
      total += sigmoidf(acc) * normed[static_cast<size_t>(stream) * hidden + lane_index];
    }
    total = total / static_cast<float>(streams);
  } else {
    total = up_combine_lane<true>(weight_up, low, normed, lane_index, hidden, streams, lowrank);
  }
  if (lane == 0) mixed[lane_index] = total;
}

// Prompt rows of `q4r_hc_down`, step one: grid (C, m), 256 threads, the
// decode mixer's `hc_stream_block` per token and stream, in place on the state
// rows. Writes n_j, xn and inv_j for `q4r_hc_dots_rows`. Token t's rows are
// `C * H` apart, its sublayer output `H`, its inject weights `w_stride`.
extern "C" __global__ void __launch_bounds__(256) q4r_hc_prep_rows(float* state,
                                                                   const float* __restrict__ branch,
                                                                   const float* __restrict__ inject_weights,
                                                                   int w_stride,
                                                                   int add,
                                                                   const float* __restrict__ norm_weight,
                                                                   float* __restrict__ normed,
                                                                   float* __restrict__ xn_out,
                                                                   float* __restrict__ inverse_out,
                                                                   int hidden,
                                                                   int streams,
                                                                   float eps) {
  __shared__ float scratch[32];
  const int j = blockIdx.x;
  const size_t t = blockIdx.y;
  const size_t row = t * streams * hidden + static_cast<size_t>(j) * hidden;
  const float inverse =
      hc_stream_block(state + row, branch + t * hidden, add ? inject_weights[t * w_stride + j] : 0.0f,
                      add, norm_weight + static_cast<size_t>(j) * hidden, xn_out + row, state + row,
                      normed + row, hidden, eps, scratch);
  if (threadIdx.x == 0) inverse_out[t * streams + j] = inverse;
}

// Prompt rows of `q4r_hc_down`, step two: the stream partials of every mixer row
// for m tokens, grid (m / 8, rows / 32, C). A warp holds four mixer rows' share
// of stream j and applies each weight load to eight tokens' xn; each partial is
// `q4r_hc_down`'s lane chains and warp tree, times the same inv_j. Output
// `[m, rows, C]`.
extern "C" __global__ void q4r_hc_dots_rows(const uint16_t* __restrict__ weight,
                                            const float* __restrict__ xn,
                                            const float* __restrict__ inverse,
                                            float* __restrict__ partial,
                                            int rows,
                                            int hidden,
                                            int streams,
                                            int m) {
  const int lane = threadIdx.x & 31;
  const int j = blockIdx.z;
  const int row0 = (blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5)) * kWarpRowsW;
  const int act0 = blockIdx.x * kWarpRowsA;
  if (row0 >= rows || act0 >= m) return;
  const int nrows = min(kWarpRowsW, rows - row0);
  const int nacts = min(kWarpRowsA, m - act0);
  const int per_lane = hidden >> 8;
  const size_t width = static_cast<size_t>(streams) * hidden;
  const size_t offset = static_cast<size_t>(j) * hidden;
  float acc[kWarpRowsW][kWarpRowsA];
#pragma unroll
  for (int r = 0; r < kWarpRowsW; ++r) {
#pragma unroll
    for (int a = 0; a < kWarpRowsA; ++a) acc[r][a] = 0.0f;
  }
  for (int k = 0; k < per_lane; ++k) {
    const int chunk = lane + 32 * k;
    uint4 w[kWarpRowsW];
#pragma unroll
    for (int r = 0; r < kWarpRowsW; ++r) {
      w[r] = r < nrows ? __ldg(reinterpret_cast<const uint4*>(
                             weight + static_cast<size_t>(row0 + r) * width + offset) + chunk)
                       : make_uint4(0U, 0U, 0U, 0U);
    }
#pragma unroll
    for (int a = 0; a < kWarpRowsA; ++a) {
      if (a >= nacts) break;
      const float* x = xn + static_cast<size_t>(act0 + a) * width + offset + chunk * 8;
#pragma unroll
      for (int r = 0; r < kWarpRowsW; ++r) acc[r][a] = dot8(w[r], x, acc[r][a]);
    }
  }
#pragma unroll
  for (int r = 0; r < kWarpRowsW; ++r) {
#pragma unroll
    for (int a = 0; a < kWarpRowsA; ++a) {
      const float dot = warp_sum(acc[r][a]);
      if (lane == 0 && r < nrows && a < nacts) {
        const size_t t = static_cast<size_t>(act0 + a);
        partial[(t * rows + row0 + r) * streams + j] = dot * inverse[t * streams + j];
      }
    }
  }
}

// Prompt rows of the low-rank mix: low[t, row] from the stream partials, as
// `q4r_hc_up` computes it; token t's row goes to `low + t * low_stride`.
extern "C" __global__ void q4r_hc_combine_rows(const float* __restrict__ partial,
                                               float* __restrict__ low,
                                               int low_stride,
                                               int rows,
                                               int streams,
                                               int split,
                                               float inv_c,
                                               int m) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<size_t>(m) * rows) return;
  const size_t t = index / rows;
  const int row = static_cast<int>(index - t * rows);
  low[t * low_stride + row] =
      hc_combine(partial + index * streams, streams, row, split, inv_c);
}

// `q4r_hc_up`'s up projection and stream combine for m tokens, grid
// (hidden / 8, m / 8): token t's low-rank
// mix is `low + t * low_stride`, its normed streams and output `C * H` and `H` on.
extern "C" __global__ void q4r_hc_up_combine_rows(const uint16_t* __restrict__ weight_up,
                                                  const float* __restrict__ low,
                                                  int low_stride,
                                                  const float* __restrict__ normed,
                                                  float* __restrict__ mixed,
                                                  int hidden,
                                                  int streams,
                                                  int lowrank,
                                                  int m) {
  const int lane_index = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (lane_index >= hidden) return;
  const int act0 = blockIdx.y * 8;
  const int acts = min(8, m - act0);
  for (int a = 0; a < acts; ++a) {
    const size_t t = static_cast<size_t>(act0 + a);
    const float total = up_combine_lane<false>(weight_up, low + t * low_stride,
                                               normed + t * streams * hidden, lane_index, hidden,
                                               streams, lowrank);
    if ((threadIdx.x & 31) == 0) mixed[t * hidden + lane_index] = total;
  }
}



// Per value head: out = core * rsqrt(mean(core^2) + eps) * w * sigmoid(z), the
// Qwen4 DeltaNet gated norm (`output_gate_type: "sigmoid"`, weight applied
// directly). One block per value head, one thread per lane.
extern "C" __global__ void q4r_gated_rmsnorm_sigmoid(const float* __restrict__ core,
                                                     const float* __restrict__ z,
                                                     const float* __restrict__ weight,
                                                     float* __restrict__ out,
                                                     int value_head_dim,
                                                     float eps) {
  __shared__ float scratch[32];
  gated_norm_body(core, z, weight, out, blockIdx.x, value_head_dim, eps, scratch);
}

// `q4r_gated_rmsnorm_sigmoid` for gridDim.y tokens of `[value_heads * dv]` rows.
extern "C" __global__ void q4r_gated_rmsnorm_sigmoid_rows(const float* __restrict__ core,
                                                          const float* __restrict__ z,
                                                          const float* __restrict__ weight,
                                                          float* __restrict__ out,
                                                          int value_head_dim,
                                                          float eps) {
  __shared__ float scratch[32];
  const size_t row = static_cast<size_t>(blockIdx.y) * gridDim.x * value_head_dim;
  gated_norm_body(core + row, z + row, weight, out + row, blockIdx.x, value_head_dim, eps,
                  scratch);
}

// The MoE output with the shared expert stacked as slot `top_k`:
//   y = sum_{r < top_k} w_r * out_r + sigmoid(gate_logits[experts]) * out_{top_k},
// where `gate_logits` is the router GEMV's output with the shared-expert gate
// logit appended after the `experts` router logits.
extern "C" __global__ void q4r_moe_combine(const float* __restrict__ expert_out,
                                           const float* __restrict__ weights,
                                           const float* __restrict__ gate_logits,
                                           float* __restrict__ output,
                                           int hidden,
                                           int top_k,
                                           int experts) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= hidden) return;
  output[column] =
      moe_combine_body(expert_out, weights, gate_logits[experts], column, hidden, top_k);
}

// `q4r_moe_combine` for gridDim.y tokens: token t's slots are
// `expert_out + t * (top_k + 1) * H`, its weights `weights + t * top_k` and its
// shared-expert gate logit `shared_gate[t]`.
extern "C" __global__ void q4r_moe_combine_rows(const float* __restrict__ expert_out,
                                                const float* __restrict__ weights,
                                                const float* __restrict__ shared_gate,
                                                float* __restrict__ output,
                                                int hidden,
                                                int top_k) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= hidden) return;
  const size_t t = blockIdx.y;
  output[t * hidden + column] =
      moe_combine_body(expert_out + t * (top_k + 1) * hidden, weights + t * top_k,
                       shared_gate[t], column, hidden, top_k);
}

// PLE gate, one block per stream c. `kv` is [key (C * H) | value (H)], the fused
// key/value projections of the token's n-gram embedding; `state` is x.
//   k_c = rmsnorm(key_c) (1 + wk_c),  q_c = rmsnorm(x_c) (1 + wq_c)
//   g_c = <k_c, q_c> / sqrt(H);  g_c = sign(g_c) sqrt(max(|g_c|, 1e-6))
//   gated_c = sigmoid(g_c) * value;  normed_c = rmsnorm(gated_c) (1 + wconv_c)
extern "C" __global__ void q4r_ple_gate(const float* __restrict__ kv,
                                        const float* __restrict__ state,
                                        const float* __restrict__ norm_key,
                                        const float* __restrict__ norm_query,
                                        const float* __restrict__ norm_conv,
                                        float* __restrict__ gated,
                                        float* __restrict__ normed,
                                        int hidden,
                                        int streams,
                                        float eps) {
  __shared__ float scratch[32];
  ple_gate_body(kv, state, norm_key, norm_query, norm_conv, gated, normed, hidden, streams, eps,
                blockIdx.x, scratch);
}

// `q4r_ple_gate` for gridDim.y tokens: token t's kv row is `(C + 1) * H` on, its
// state, gated and normed rows `C * H` on.
extern "C" __global__ void q4r_ple_gate_rows(const float* __restrict__ kv,
                                             const float* __restrict__ state,
                                             const float* __restrict__ norm_key,
                                             const float* __restrict__ norm_query,
                                             const float* __restrict__ norm_conv,
                                             float* __restrict__ gated,
                                             float* __restrict__ normed,
                                             int hidden,
                                             int streams,
                                             float eps) {
  __shared__ float scratch[32];
  const size_t t = blockIdx.y;
  const size_t width = static_cast<size_t>(streams) * hidden;
  ple_gate_body(kv + t * (width + hidden), state + t * width, norm_key, norm_query, norm_conv,
                gated + t * width, normed + t * width, hidden, streams, eps, blockIdx.x,
                scratch);
}

// PLE dilated depthwise causal conv and residual add, one thread per channel:
//   x += gated + silu(sum_tap w[tap] * in[t - (K - 1 - tap) * dilation])
// where `in` is normed for the current token and the conv state (the last
// (K - 1) * dilation normed rows, oldest first) before it; then the state shifts
// one row and takes the current one.
extern "C" __global__ void q4r_ple_conv(float* __restrict__ state,
                                        const float* __restrict__ gated,
                                        const float* __restrict__ normed,
                                        float* __restrict__ conv_state,
                                        const float* __restrict__ conv_weight,
                                        int width,
                                        int kernel,
                                        int dilation) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= width) return;
  ple_conv_body(state, gated, normed, conv_state, conv_weight, channel, width, kernel, dilation);
}

// `q4r_ple_conv` over m tokens in order: each channel's thread steps the conv
// state through token 0, 1, ... exactly as m single-token launches.
extern "C" __global__ void q4r_ple_conv_rows(float* __restrict__ state,
                                             const float* __restrict__ gated,
                                             const float* __restrict__ normed,
                                             float* __restrict__ conv_state,
                                             const float* __restrict__ conv_weight,
                                             int width,
                                             int kernel,
                                             int dilation,
                                             int m) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= width) return;
  for (int t = 0; t < m; ++t) {
    const size_t row = static_cast<size_t>(t) * width;
    ple_conv_body(state + row, gated + row, normed + row, conv_state, conv_weight, channel,
                  width, kernel, dilation);
  }
}

// Group a prompt chunk's routed slots by expert for `salt_v2_stream_rows_experts`.
//
// `ids` is the router's [m, top_k]; slot (t, r) is `t * (top_k + 1) + r`, and slot
// (t, top_k) is token t's shared expert, stacked as expert `experts`. Thread e
// lists every slot routed to expert e in token order, then cuts the list into
// items `{e, start, count}` of at most `group` slots. One block of at least
// `experts + 1` threads; `m * top_k` ids staged in dynamic shared memory.
extern "C" __global__ void q4r_group_experts(const uint32_t* __restrict__ ids,
                                             uint32_t m,
                                             uint32_t top_k,
                                             uint32_t experts,
                                             uint32_t group,
                                             uint32_t* __restrict__ slot_ids,
                                             uint32_t* __restrict__ items,
                                             uint32_t* __restrict__ item_count) {
  extern __shared__ uint32_t staged[];
  __shared__ uint32_t slot_offset[1025];
  __shared__ uint32_t item_offset[1025];
  const uint32_t total = m * top_k;
  for (uint32_t index = threadIdx.x; index < total; index += blockDim.x) {
    staged[index] = ids[index];
  }
  __syncthreads();
  const uint32_t expert = threadIdx.x;
  uint32_t count = 0U;
  if (expert < experts) {
    for (uint32_t index = 0; index < total; ++index) count += staged[index] == expert ? 1U : 0U;
  } else if (expert == experts) {
    count = m;
  }
  const uint32_t own_items = (count + group - 1U) / group;
  if (expert <= experts) {
    slot_offset[expert + 1U] = count;
    item_offset[expert + 1U] = own_items;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    slot_offset[0] = 0U;
    item_offset[0] = 0U;
    for (uint32_t e = 1; e <= experts + 1U; ++e) {
      slot_offset[e] += slot_offset[e - 1U];
      item_offset[e] += item_offset[e - 1U];
    }
    *item_count = item_offset[experts + 1U];
  }
  __syncthreads();
  if (expert > experts) return;
  const uint32_t slots = top_k + 1U;
  uint32_t next = slot_offset[expert];
  if (expert < experts) {
    for (uint32_t index = 0; index < total; ++index) {
      if (staged[index] == expert) {
        const uint32_t t = index / top_k;
        slot_ids[next++] = t * slots + (index - t * top_k);
      }
    }
  } else {
    for (uint32_t t = 0; t < m; ++t) slot_ids[next++] = t * slots + top_k;
  }
  const uint32_t first_item = item_offset[expert];
  for (uint32_t j = 0; j < own_items; ++j) {
    uint32_t* item = items + 3U * (first_item + j);
    item[0] = expert;
    item[1] = slot_offset[expert] + j * group;
    item[2] = min(group, count - j * group);
  }
}
