// One checksum per warp keeps every 16-byte read observable.
extern "C" __global__ void read_stream(const uint4 *input, unsigned *output) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  uint4 v = input[i];
  unsigned s = v.x ^ v.y ^ v.z ^ v.w;
  for (int d = 16; d; d /= 2)
    s ^= __shfl_down_sync(0xffffffffu, s, d);
  if (!(i & 31))
    output[i / 32] = s;
}
