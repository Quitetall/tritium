// Qwen4 mixture-of-experts kernels for the device-resident decode executor.
//
// A Qwen4 MoE layer is: router logits (a 2048 -> 256 projection), softmax over
// all experts in fp32, top-8 by probability, renormalised so the eight weights
// sum to one; each selected expert runs gate_up (2048 -> 1024, gate rows 0..511,
// up rows 512..1023), silu(gate) * up, and down (512 -> 2048); the layer output
// is sum_k w_k * y_k + sigmoid(shared_gate . x) * shared_mlp(x). The projections
// run on the row-stream SALT V2 GEMVs (`salt_v2_stream_f32_experts` for the
// routed experts); these kernels are everything in between, so routing never
// leaves the device.
//
// Fast tier: `expf` and tree reductions, so results are close to, not bit-equal
// to, the host reference. The file is built with `--fmad=false` so the combine's
// multiply-adds round exactly as the host's separate f32 multiply and add.

#include <stdint.h>

namespace {

// Experts held per lane by the router: 32 lanes x 16 = up to 512 experts.
constexpr uint32_t kRouterPerLane = 16U;
constexpr uint32_t kRouterMaxExperts = 32U * kRouterPerLane;
constexpr uint32_t kRouterMaxTopK = 32U;
constexpr uint32_t kRouterWarpsPerBlock = 4U;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xFFFFFFFFU, value, offset);
  }
  return value;
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(0xFFFFFFFFU, value, offset));
  }
  return value;
}

// Ranking key: larger logit first, then lower expert index. The logit's bits are
// mapped to an unsigned integer with the same total order (negative floats have
// every bit flipped, positive ones only the sign), and the index is stored
// inverted in the low word, so the maximum key is the next expert to select.
// -0.0 is folded into +0.0 first so the two zeros tie as they do numerically.
__device__ __forceinline__ unsigned long long router_key(float logit, uint32_t expert) {
  const float canonical = logit == 0.0f ? 0.0f : logit;
  const uint32_t bits = __float_as_uint(canonical);
  const uint32_t ordered = (bits & 0x80000000U) != 0U ? ~bits : bits | 0x80000000U;
  return (static_cast<unsigned long long>(ordered) << 32U) |
         static_cast<unsigned long long>(~expert);
}

__device__ __forceinline__ unsigned long long warp_max_key(unsigned long long key) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned long long other = __shfl_xor_sync(0xFFFFFFFFU, key, offset);
    key = other > key ? other : key;
  }
  return key;
}

}  // namespace

// Top-k routing for m token rows: one warp per row.
//
// `logits` is [m, expert_count]; `expert_ids` and `weights` are [m, top_k] in rank
// order (highest probability first), exactly the layout of torch.topk's outputs.
// Probabilities are softmax(logits) in fp32 (max-subtracted, `expf`, warp-tree
// sum). The weights are the selected probabilities divided by their sum, summed
// in rank order.
//
// Ranking. Experts are ranked by fp32 logit, ties to the LOWER expert index.
// Softmax is strictly monotonic, so this is the exact top-k of the true
// probabilities. torch.topk ranks the rounded fp32 probabilities instead and
// documents no order among equal values; the two can differ only when distinct
// logits round to the same fp32 probability (or exactly equal logits), where
// torch's choice is unspecified anyway. Lowest index is the deterministic rule.
//
// Requires expert_count <= 512, top_k <= min(32, expert_count); the host checks.
// A NaN logit makes every weight of its row NaN, for the caller's finite check.
extern "C" __global__ void q4_router_topk(const float* __restrict__ logits,
                                          uint32_t* __restrict__ expert_ids,
                                          float* __restrict__ weights,
                                          uint32_t m,
                                          uint32_t expert_count,
                                          uint32_t top_k) {
  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t row = blockIdx.x * kRouterWarpsPerBlock + (threadIdx.x >> 5U);
  if (row >= m) return;
  const float* row_logits = logits + static_cast<size_t>(row) * expert_count;

  float local[kRouterPerLane];
  float row_max = -INFINITY;
  bool any_nan = false;
#pragma unroll
  for (uint32_t j = 0; j < kRouterPerLane; ++j) {
    const uint32_t expert = j * 32U + lane;
    local[j] = expert < expert_count ? row_logits[expert] : -INFINITY;
    any_nan |= isnan(local[j]);
    row_max = fmaxf(row_max, local[j]);
  }
  row_max = warp_max(row_max);
  any_nan = __any_sync(0xFFFFFFFFU, any_nan);

  float partial = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kRouterPerLane; ++j) {
    const uint32_t expert = j * 32U + lane;
    if (expert < expert_count) partial += expf(local[j] - row_max);
  }
  const float denominator = warp_sum(partial);

  // Rank selection: top_k rounds of a warp-wide argmax over untaken experts.
  uint32_t taken = 0U;
  uint32_t chosen_expert = 0U;  // lane r keeps rank r's expert
  float chosen_logit = 0.0f;
  for (uint32_t rank = 0; rank < top_k; ++rank) {
    unsigned long long best = 0ULL;
#pragma unroll
    for (uint32_t j = 0; j < kRouterPerLane; ++j) {
      const uint32_t expert = j * 32U + lane;
      if (expert < expert_count && (taken & (1U << j)) == 0U) {
        const unsigned long long key = router_key(local[j], expert);
        best = key > best ? key : best;
      }
    }
    best = warp_max_key(best);
    const uint32_t winner = ~static_cast<uint32_t>(best & 0xFFFFFFFFULL);
    if ((winner & 31U) == lane) {
      const uint32_t slot = winner >> 5U;
#pragma unroll
      for (uint32_t j = 0; j < kRouterPerLane; ++j) {
        if (j == slot) taken |= 1U << j;
      }
    }
    // Broadcast the winner's logit from its owning lane.
    float owner_logit = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kRouterPerLane; ++j) {
      if (j == (winner >> 5U)) owner_logit = local[j];
    }
    const float winner_logit = __shfl_sync(0xFFFFFFFFU, owner_logit, winner & 31U);
    if (lane == rank) {
      chosen_expert = winner;
      chosen_logit = winner_logit;
    }
  }

  // Probability of each chosen expert, then renormalise over the top_k in rank order.
  const float probability = expf(chosen_logit - row_max) / denominator;
  float selected_sum = 0.0f;
  for (uint32_t rank = 0; rank < top_k; ++rank) {
    selected_sum += __shfl_sync(0xFFFFFFFFU, probability, rank);
  }
  if (lane < top_k) {
    const size_t out = static_cast<size_t>(row) * top_k + lane;
    expert_ids[out] = chosen_expert;
    weights[out] = any_nan ? __int_as_float(0x7FC00000) : probability / selected_sum;
  }
}

// silu(gate) * up for each expert slot of a stacked gate_up output.
//
// `gate_up` is [slots, 2 * intermediate] (gate first, then up, the `.chunk(2)`
// split of `experts.gate_up_proj`); `output` is [slots, intermediate], ready to be
// the per-slot activation of the down projection. silu(g) = g / (1 + exp(-g)).
extern "C" __global__ void q4_expert_swiglu(const float* __restrict__ gate_up,
                                            float* __restrict__ output,
                                            uint32_t slots,
                                            uint32_t intermediate) {
  const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<uint64_t>(slots) * intermediate) return;
  const uint64_t slot = index / intermediate;
  const uint64_t column = index - slot * intermediate;
  const float* row = gate_up + slot * 2U * intermediate;
  const float gate = row[column];
  const float up = row[intermediate + column];
  output[index] = gate / (1.0f + expf(-gate)) * up;
}

// MoE layer output for m token rows:
//   out[t, c] = sum_{r < top_k} weights[t, r] * expert_out[t * top_k + r, c]
//             + sigmoid(shared_gate[t]) * shared_out[t, c].
//
// `expert_out` is the down projection's [m * top_k, hidden] output (slot order =
// router rank order), `shared_gate` the shared-expert gate's [m] logits and
// `shared_out` the shared MLP's [m, hidden] output. The routed sum runs in rank
// order from 0.0f, each term a separate multiply and add (`--fmad=false`), and the
// shared term is added last. The reference instead index_adds experts in
// ascending expert-id order in the model dtype; that order only moves rounding.
extern "C" __global__ void q4_moe_combine(const float* __restrict__ expert_out,
                                          const float* __restrict__ weights,
                                          const float* __restrict__ shared_gate,
                                          const float* __restrict__ shared_out,
                                          float* __restrict__ output,
                                          uint32_t m,
                                          uint32_t top_k,
                                          uint32_t hidden) {
  const uint32_t column = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t token = blockIdx.y;
  if (column >= hidden || token >= m) return;
  const float* token_weights = weights + static_cast<size_t>(token) * top_k;
  const float* slots = expert_out + static_cast<size_t>(token) * top_k * hidden + column;
  float sum = 0.0f;
  for (uint32_t rank = 0; rank < top_k; ++rank) {
    sum += token_weights[rank] * slots[static_cast<size_t>(rank) * hidden];
  }
  const float gate = 1.0f / (1.0f + expf(-shared_gate[token]));
  const size_t out = static_cast<size_t>(token) * hidden + column;
  output[out] = sum + gate * shared_out[out];
}
