// Qwen4-35B-A3B short-context draft only. Each input pairs the target's
// undivided 8192-value HC residual with the NEXT token's shared embedding.
// ctrl rows: [zero-based KV position, shifted token id, 0, 0].
// All draft query/key positions use the same origin; RoPE is relative.
extern "C" __global__ void q4m_norm(const float* hc, const uint16_t* table,
                                    const int* ctrl, const float* hn, const float* en,
                                    float* hx, float* ex) {
  const int t = blockIdx.x;
  const bool state = blockIdx.y == 0;
  const int width = state ? 8192 : 2048;
  const int token = ctrl[t * 4 + 1];
  __shared__ float scratch[32];
  float sum = 0.f;
  for (int j = threadIdx.x; j < width; j += 256) {
    const float x = state ? hc[t*8192+j] : bf16_lo(table[token*2048+j]);
    sum = fmaf(x, x, sum);
  }
  float inv = rsqrtf(block_sum(sum, scratch) / width + 1e-6f);
  for (int j = threadIdx.x; j < width; j += 256) {
    if (state) hx[t*8192+j] = hc[t*8192+j] * inv * (1.f + hn[j]);
    else ex[t*2048+j] = bf16_lo(table[token*2048+j]) * inv * (1.f + en[j]);
  }
}

extern "C" __global__ void q4m_add(float* hc, const float* embedding) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  hc[i] += embedding[(i / 8192) * 2048 + i % 2048];
}

// One warp owns one output row; y selects the router slot. Each lane
// decodes eight D2 trits per plane in registers. No selected dense matrix,
// lookup table, or expanded expert weights are written to global memory.
extern "C" __global__ void q4m_experts(const uint16_t* bf, const uint8_t* d2,
                                      const uint16_t* scales, const uint32_t* ids,
                                      const float* x, float* out, int rows, int k,
                                      int stride, int packed) {
  const int slot = blockIdx.y;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int expert = ids[slot];
  const float* input = x + slot * stride;
  float sum = 0.f;
  for (int chunk = threadIdx.x & 31; chunk < k/8; chunk += 32) {
    const float* a = input + chunk*8;
    if (packed) {
      const int r = (2 * expert * rows + row);
      const int j = r * (k/8) + chunk;
      const int plane = rows * (k/8);
      const uint16_t* words = reinterpret_cast<const uint16_t*>(d2);
      const unsigned u = words[j], v = words[j+plane];
      const float s0 = q8_scale(scales, j/16);
      const float s1 = q8_scale(scales, (j+plane)/16);
#pragma unroll
      for (int i=0; i<8; ++i) {
        const int x0 = static_cast<int>((u >> (2*i)) & 3) - 1;
        const int x1 = static_cast<int>((v >> (2*i)) & 3) - 1;
        sum = fmaf(s0*x0+s1*x1, a[i], sum);
      }
    } else {
      const int j = (expert*rows+row)*(k/8)+chunk;
      sum = dot8(__ldcs(reinterpret_cast<const uint4*>(bf)+j), a, sum);
    }
  }
  sum = warp_sum(sum);
  if ((threadIdx.x & 31)==0) out[slot*rows+row]=sum;
}
