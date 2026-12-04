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

}  // namespace

// x[j * H + i] = e[i] for every stream j: `embedding.repeat(1, 1, hc_count)`.
extern "C" __global__ void q4r_init_streams(const float* __restrict__ embedding,
                                            float* __restrict__ state,
                                            int hidden,
                                            int streams) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < hidden * streams) state[index] = embedding[index % hidden];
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

// One block per stream j: optionally x_j += w_j * y (the previous sublayer's
// pending residual update), then n_j = rmsnorm(x_j) * (1 + norm_j), the grouped
// `hc_norm` of the next hyper-connection.
extern "C" __global__ void q4r_hc_norm(float* __restrict__ state,
                                       const float* __restrict__ sublayer_out,
                                       const float* __restrict__ inject_weights,
                                       int add,
                                       const float* __restrict__ norm_weight,
                                       float* __restrict__ normed,
                                       int hidden,
                                       float eps) {
  __shared__ float scratch[32];
  const int stream = blockIdx.x;
  float* row = state + static_cast<size_t>(stream) * hidden;
  const float* weight = norm_weight + static_cast<size_t>(stream) * hidden;
  float* out = normed + static_cast<size_t>(stream) * hidden;
  const float inject = add ? inject_weights[stream] : 0.0f;
  float squares = 0.0f;
  for (int index = threadIdx.x; index < hidden; index += blockDim.x) {
    float value = row[index];
    if (add) {
      value += sublayer_out[index] * inject;
      row[index] = value;
    }
    squares += value * value;
  }
  const float inverse = rsqrtf(block_sum(squares, scratch) / static_cast<float>(hidden) + eps);
  for (int index = threadIdx.x; index < hidden; index += blockDim.x) {
    out[index] = row[index] * inverse * (1.0f + weight[index]);
  }
}

// Dense bf16 GEMV, one warp per output row, eight rows per 256-thread block:
// y[row] = epilogue(sum_k W[row, k] * x[k]). `k` must be a multiple of 256 and
// `x` 16-byte aligned.
extern "C" __global__ void q4r_gemv_bf16_warp(const uint16_t* __restrict__ weight,
                                              const float* __restrict__ input,
                                              float* __restrict__ output,
                                              int rows,
                                              int k,
                                              int mode,
                                              int split,
                                              float inv_c) {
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
  if (lane == 0) output[row] = epilogue(acc, mode, row, split, inv_c);
}

// Dense bf16 GEMV for long rows: one 256-thread block per output row, the row's
// k split over the block's eight warps.
extern "C" __global__ void q4r_gemv_bf16_block(const uint16_t* __restrict__ weight,
                                               const float* __restrict__ input,
                                               float* __restrict__ output,
                                               int rows,
                                               int k,
                                               int mode,
                                               int split,
                                               float inv_c) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const uint4* w = reinterpret_cast<const uint4*>(weight + static_cast<size_t>(row) * k);
  const int chunks = k >> 3;
  float acc = 0.0f;
#pragma unroll 4
  for (int chunk = threadIdx.x; chunk < chunks; chunk += blockDim.x) {
    acc = dot8(__ldcs(w + chunk), input + chunk * 8, acc);
  }
  const float total = block_sum(acc, scratch);
  if (threadIdx.x == 0) output[row] = epilogue(total, mode, row, split, inv_c);
}

// The hyper-connection up projection fused with the stream combine: one warp per
// hidden lane i computes mix_j = W_up[j * H + i, :] . low for each stream j and
// writes u[i] = (1 / C) * sum_j sigmoid(mix_j) * n[j * H + i]. `lowrank` must be a
// multiple of 256.
extern "C" __global__ void q4r_hc_up_combine(const uint16_t* __restrict__ weight_up,
                                             const float* __restrict__ low,
                                             const float* __restrict__ normed,
                                             float* __restrict__ mixed,
                                             int hidden,
                                             int streams,
                                             int lowrank) {
  const int lane = threadIdx.x & 31;
  const int lane_index = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (lane_index >= hidden) return;
  const int chunks = lowrank >> 3;
  float total = 0.0f;
  for (int stream = 0; stream < streams; ++stream) {
    const int row = stream * hidden + lane_index;
    const uint4* w = reinterpret_cast<const uint4*>(weight_up + static_cast<size_t>(row) * lowrank);
    float acc = 0.0f;
    for (int chunk = lane; chunk < chunks; chunk += 32) {
      acc = dot8(__ldcs(w + chunk), low + chunk * 8, acc);
    }
    acc = warp_sum(acc);
    total += sigmoidf(acc) * normed[row];
  }
  if (lane == 0) mixed[lane_index] = total / static_cast<float>(streams);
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
  const int lane = threadIdx.x;
  const int index = blockIdx.x * value_head_dim + lane;
  const float value = lane < value_head_dim ? core[index] : 0.0f;
  const float inverse =
      rsqrtf(block_sum(value * value, scratch) / static_cast<float>(value_head_dim) + eps);
  if (lane < value_head_dim) out[index] = value * inverse * weight[lane] * sigmoidf(z[index]);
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
  float sum = 0.0f;
  for (int rank = 0; rank < top_k; ++rank) {
    sum += weights[rank] * expert_out[static_cast<size_t>(rank) * hidden + column];
  }
  const float gate = sigmoidf(gate_logits[experts]);
  output[column] = sum + gate * expert_out[static_cast<size_t>(top_k) * hidden + column];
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
  const int stream = blockIdx.x;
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
