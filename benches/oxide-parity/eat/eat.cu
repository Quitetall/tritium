// Matched reference for validated buffers, with the same launch ABI as Rust.
extern "C" __global__ void eat_step(float *__restrict__ w,
                                    const float *__restrict__ g,
                                    int *__restrict__ r, int n, double units) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  long long previous = (long long)w[i] * 65536 + r[i];
  double scaled = fmin(0x1p33, fmax(-0x1p33, (double)g[i] * units));
  long long latent =
      max(-2147483647LL, min(2147483647LL, previous - __double2ll_rd(scaled)));
  int trit = (latent >= 32768) - (latent <= -32768);
  w[i] = (float)trit;
  r[i] = (int)latent - trit * 65536;
}
