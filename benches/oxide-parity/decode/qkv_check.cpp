#include "../driver.hpp"

// Compare fused QKV against the two deployed operations, including the
// degenerate zero row, and keep outputs disjoint to detect missed stores.
int main(int argc, char **argv) {
  if (argc != 2 && argc != 3)
    return 2;
  CUDA(cuInit(0));
  CUdevice dev;
  CUcontext ctx;
  CUDA(cuDeviceGet(&dev, 0));
  CUDA(cuDevicePrimaryCtxRetain(&ctx, dev));
  CUDA(cuCtxSetCurrent(ctx));
  CUmodule module;
  CUDA(cuModuleLoad(&module, argv[1]));
  CUfunction norm, gemv, fused;
  CUDA(cuModuleGetFunction(&norm, module, "rmsnorm_quant_i8"));
  CUDA(cuModuleGetFunction(&gemv, module, "packed5_gemv"));
  CUDA(cuModuleGetFunction(&fused, module, "packed5_norm_qkv"));
  CUfunction coop;
  if (argc == 3)
    CUDA(cuModuleGetFunction(&coop, module, "cooperative_projection"));
  std::mt19937 rng(700);
  int k = 2560, m = 1, rb = 512;
  for (int n : {3840, 13824}) {
    if (n != 3840 && argc == 2)
      continue;
    float eps = 1e-5f;
    auto alloc = [](size_t bytes) {
      CUdeviceptr p;
      CUDA(cuMemAlloc(&p, bytes));
      return p;
    };
    auto x = alloc(4 * k), gain = alloc(4 * k), w = alloc(n * rb),
         scales = alloc(4 * n), q = alloc(k), scale = alloc(4),
         ref = alloc(4 * n), out = alloc(4 * n);
    std::vector<unsigned char> packed(n * rb);
    for (auto &v : packed)
      v = ((rng() % 243) * 256 + 242) / 243;
    CUDA(cuMemcpyHtoD(w, packed.data(), packed.size()));
    std::vector<float> row(k), weights(k), s(n);
    std::vector<unsigned> a(n), b(n);
    void *r[] = {&x, &gain, &eps, &k, &q, &scale, &w};
    void *g[] = {&q, &w, &scales, &scale, &ref, &m, &n, &k, &rb};
    void *f[] = {&x, &gain, &eps, &w, &scales, &out};
    for (int test = 0; test < 16; ++test) {
      for (auto &v : row)
        v = test == 0 ? 0.0f : float(int(rng() % 8193) - 4096) / 127;
      for (auto &v : weights)
        v = float(int(rng() % 1025) - 512) / 255;
      for (auto &v : s)
        v = float(rng() % 512) / 4096;
      CUDA(cuMemcpyHtoD(x, row.data(), 4 * k));
      CUDA(cuMemcpyHtoD(gain, weights.data(), 4 * k));
      CUDA(cuMemcpyHtoD(scales, s.data(), 4 * n));
      CUDA(cuMemsetD32(ref, 0x7fc00000, n));
      CUDA(cuMemsetD32(out, 0x7fc00001, n));
      CUDA(cuLaunchKernel(norm, 49, 1, 1, 256, 1, 1, 0, nullptr, r, nullptr));
      CUDA(
          cuLaunchKernel(gemv, n / 8, 1, 1, 256, 1, 1, 0, nullptr, g, nullptr));
      if (argc == 3) {
        // Poison the intermediate buffers so the reference cannot supply
        // the result if normalization or the grid barrier is missing.
        CUDA(cuMemsetD8(q, 0xff, k));
        CUDA(cuMemsetD32(scale, 0x7fc00000, 1));
        void *args[] = {&x, &gain, &eps, &w, &scales, &out, &q, &scale, &n};
        CUDA(cuLaunchCooperativeKernel(coop, 120, 1, 1, 256, 1, 1, 0, nullptr,
                                       args));
      } else {
        CUDA(cuLaunchKernel(fused, n / 32, 1, 1, 256, 1, 1, 0, nullptr, f,
                            nullptr));
      }
      CUDA(cuMemcpyDtoH(a.data(), ref, n * 4));
      CUDA(cuMemcpyDtoH(b.data(), out, n * 4));
      if (a != b) {
        auto i = std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin();
        std::fprintf(stderr, "test %d row %td: %08x vs %08x\n", test, i, a[i],
                     b[i]);
        return 1;
      }
      std::printf("rows=%d test %d PASS\n", n, test);
    }
    for (auto ptr : {x, gain, w, scales, q, scale, ref, out})
      CUDA(cuMemFree(ptr));
  }
  CUDA(cuModuleUnload(module));
  CUDA(cuDevicePrimaryCtxRelease(dev));
}
