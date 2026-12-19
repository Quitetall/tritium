#include "../driver.hpp"
#include <cstdint>
#include <limits>

extern "C" void cpu_eat(float *, const float *, int32_t *, size_t, float,
                        uint64_t);

int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  const int pairs = std::stoi(argv[3]);
  CUDA(cuInit(0));
  CUdevice device;
  CUDA(cuDeviceGet(&device, 0));
  CUcontext ctx;
  CUDA(cuDevicePrimaryCtxRetain(&ctx, device));
  CUDA(cuCtxSetCurrent(ctx));
  CUstream stream;
  CUDA(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  CUmodule modules[2];
  CUfunction f[2];
  for (int k : {0, 1}) {
    CUDA(cuModuleLoad(&modules[k], argv[k + 1]));
    CUDA(cuModuleGetFunction(&f[k], modules[k], "eat_step"));
    int regs;
    CUDA(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, f[k]));
    std::fprintf(stderr, "%s registers %d\n", k ? "oxide" : "nvcc", regs);
  }
  CUevent start, stop;
  CUDA(cuEventCreate(&start, 0));
  CUDA(cuEventCreate(&stop, 0));
  constexpr int max_n = 1 << 24;
  CUdeviceptr dw, dg, dr;
  for (auto ptr : {&dw, &dg, &dr})
    CUDA(cuMemAlloc(ptr, (max_n + 2) * 4));
  std::puts("n,pair,first,batch,nvcc_us,oxide_us");
  for (int n :
       {0, 1, 31, 32, 33, 255, 256, 257, 4096, 4099, 65536, 1048576, max_n}) {
    CUdeviceptr w = dw + 4, g = dg + 4, r = dr + 4;
    double units = 0;
    void *args[] = {&w, &g, &r, &n, &units};
    auto launch = [&](int k) {
      if (n)
        CUDA(cuLaunchKernel(f[k], (n + 255) / 256, 1, 1, 256, 1, 1, 0, stream,
                            args, nullptr));
    };
    size_t size = (n + 2) * 4;
    int steps = n <= 65536 ? 32 : 2;
    for (int k : {0, 1}) {
      std::mt19937 rng(4090);
      std::vector<float> weights(n + 2), grad(n + 2);
      std::vector<int32_t> state(n + 2);
      std::vector<uint32_t> result(n + 2);
      for (int i = 0; i < n + 2; i++) {
        weights[i] = int(rng() % 3) - 1;
        state[i] = int(rng() % 65536) - 32768;
      }
      constexpr int edge[] = {0,      32767,     32768,    -32767,
                              -32768, INT32_MAX, INT32_MIN};
      for (int i = 1; i <= std::min(n, 70); i++) {
        weights[i] = 0;
        state[i] = edge[(i - 1) % 7];
      }
      CUDA(cuMemcpyHtoD(dw, weights.data(), size));
      CUDA(cuMemcpyHtoD(dr, state.data(), size));
      for (int t = 1; t <= steps; t++) {
        constexpr float rates[] = {0.0f, 0.001f,    1.f / 512,       0.125f,
                                   1.f,  0x1p-149f, 0x1.fffffep127f, 0.01f};
        float lr = t <= 24 ? (t == 1 ? 0.001f : 0.125f) : rates[t - 25];
        units = double(lr) * 65536;
        for (auto &x : grad) {
          if (t <= 16)
            x = (int(rng() % 65537) - 32768) / 4096.f;
          else {
            x = std::bit_cast<float>(static_cast<uint32_t>(rng()));
            if (!std::isfinite(x))
              x = 0;
          }
        }
        constexpr float special[] = {
            0,    -0.f, 0x1p-149f,       -0x1p-149f,
            1,    -1,   0x1.fffffep127f, -0x1.fffffep127f,
            0.5f, -0.5f};
        for (int i = 1; i <= std::min(n, 70); i++)
          grad[i] = special[((i - 1) / 7 + t - 1) % 10];
        CUDA(cuMemcpyHtoD(dg, grad.data(), size));
        CUDA(cuCtxSynchronize());
        launch(k);
        cpu_eat(weights.data() + 1, grad.data() + 1, state.data() + 1, n, lr,
                t);
        CUDA(cuStreamSynchronize(stream));
        auto verify = [&](CUdeviceptr buf, auto &host, const char *what) {
          CUDA(cuMemcpyDtoH(result.data(), buf, size));
          for (int i = 0; i < n + 2; i++) {
            auto expected = std::bit_cast<uint32_t>(host[i]);
            if (result[i] != expected) {
              std::fprintf(
                  stderr, "kernel=%d n=%d t=%d %s[%d] expected=%08x got=%08x\n",
                  k, n, t, what, i, expected, result[i]);
              std::exit(1);
            }
          }
        };
        verify(dw, weights, "weight");
        verify(dr, state, "residual");
        verify(dg, grad, "gradient");
      }
    }
    std::fprintf(stderr, "n=%d steps=%d parity PASS\n", n, steps);
    if (!pairs || n < 256 || (n & (n - 1)))
      continue;
    w = dw;
    g = dg;
    r = dr;
    units = double(0.001f) * 65536;
    std::vector<float> gradients(n);
    std::mt19937 rng(42);
    for (auto &v : gradients)
      v = (int(rng() % 65537) - 32768) / 4096.f;
    CUDA(cuMemcpyHtoD(g, gradients.data(), n * 4));
    CUDA(cuCtxSynchronize());
    const int batch = std::clamp((1 << 25) / n, 8, 256);
    float expected = 0;
    int32_t carry = 0;
    for (int t = 1; t <= batch; t++)
      cpu_eat(&expected, &gradients.back(), &carry, 1, 0.001f, t);
    for (int pair = -2; pair < pairs; pair++) {
      double us[2];
      int first = pair & 1;
      for (int k : {first, 1 - first}) {
        CUDA(cuMemsetD32Async(w, 0, n, stream));
        CUDA(cuMemsetD32Async(r, 0, n, stream));
        CUDA(cuEventRecord(start, stream));
        for (int t = 0; t < batch; t++)
          launch(k);
        CUDA(cuEventRecord(stop, stream));
        CUDA(cuEventSynchronize(stop));
        float ms, last;
        int32_t residual;
        CUDA(cuEventElapsedTime(&ms, start, stop));
        us[k] = ms * 1000. / batch;
        CUDA(cuMemcpyDtoH(&last, w + (n - 1) * 4, 4));
        CUDA(cuMemcpyDtoH(&residual, r + (n - 1) * 4, 4));
        if (last != expected || residual != carry)
          return 1;
      }
      if (pair >= 0)
        std::printf("%d,%d,%d,%d,%.9g,%.9g\n", n, pair, first, batch, us[0],
                    us[1]);
    }
  }
  for (auto ptr : {dw, dg, dr})
    CUDA(cuMemFree(ptr));
  CUDA(cuEventDestroy(start));
  CUDA(cuEventDestroy(stop));
  CUDA(cuStreamDestroy(stream));
  for (auto m : modules)
    CUDA(cuModuleUnload(m));
  CUDA(cuDevicePrimaryCtxRelease(device));
}
