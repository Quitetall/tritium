#include <string>
// Both PTX modules use the same driver, stream, device buffers and launch ABI.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <random>
#include <vector>

void check(CUresult rc, const char *call) {
  if (rc == CUDA_SUCCESS)
    return;
  const char *message = nullptr;
  cuGetErrorString(rc, &message);
  std::fprintf(stderr, "%s: %d %s\n", call, rc, message ? message : "");
  std::exit(1);
}
#define CUDA(call) check((call), #call)

int main(int argc, char **argv) {
  if (argc != 5)
    return 2; // reference PTX, candidate PTX, candidate entry, pairs
  const int pairs = std::stoi(argv[4]);
  CUDA(cuInit(0));
  CUdevice device;
  CUDA(cuDeviceGet(&device, 0));
  CUcontext ctx;
  CUDA(cuDevicePrimaryCtxRetain(&ctx, device));
  CUDA(cuCtxSetCurrent(ctx));
  CUstream stream;
  CUDA(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  CUfunction f[2];
  CUmodule module[2];
  for (int k : {0, 1}) {
    CUDA(cuModuleLoad(&module[k], argv[1 + k]));
    CUDA(cuModuleGetFunction(&f[k], module[k],
                             k ? argv[3] : "residual_add_f32"));
    int regs;
    CUDA(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, f[k]));
    std::fprintf(stderr, "%s registers %d\n", k ? "oxide" : "nvcc", regs);
  }
  CUevent start, stop;
  CUDA(cuEventCreate(&start, 0));
  CUDA(cuEventCreate(&stop, 0));
  constexpr int max_n = 1 << 24;
  constexpr size_t bytes = (max_n + 2) * sizeof(float);
  CUdeviceptr dx, dy;
  CUDA(cuMemAlloc(&dx, bytes));
  CUDA(cuMemAlloc(&dy, bytes));
  std::vector<float> x(max_n + 2), y(max_n + 2), result(max_n + 2);
  std::mt19937 rng(4090);
  auto bits = [](float v) { return std::bit_cast<unsigned>(v); };
  auto sample = [&]() {
    return std::bit_cast<float>(static_cast<unsigned>(rng()));
  };
  for (int i = 0; i < max_n + 2; ++i) {
    x[i] = sample();
    y[i] = sample();
  }
  // Directed boundary cases in addition to random IEEE-754 patterns.
  const std::array<float, 8> special = {
      -0.f,     0.f,       0x1p-149f, -0x1p-149f,
      INFINITY, -INFINITY, NAN,       0x1.fffffep127f};
  for (int i = 0; i < 64; ++i) {
    x[i + 1] = special[i / 8];
    y[i + 1] = special[i % 8];
  }
  std::puts("n,pair,first,batch,nvcc_us,oxide_us");
  for (int n :
       {0, 1, 31, 32, 33, 255, 256, 257, 4096, 4099, 65536, 1048576, max_n}) {
    CUdeviceptr a = dx + 4, b = dy + 4;
    void *args[] = {&a, &b, &n};
    auto launch = [&](int k) {
      if (n)
        CUDA(cuLaunchKernel(f[k], (n + 255) / 256, 1, 1, 256, 1, 1, 0, stream,
                            args, nullptr));
    };
    const size_t size = (n + 2) * sizeof(float);
    for (int k : {0, 1}) {
      CUDA(cuMemcpyHtoD(dx, x.data(), size));
      CUDA(cuMemcpyHtoD(dy, y.data(), size));
      // Pageable HtoD may return after staging. Order the nonblocking stream explicitly.
      CUDA(cuCtxSynchronize());
      launch(k);
      CUDA(cuStreamSynchronize(stream));
      CUDA(cuMemcpyDtoH(result.data(), dx, size));
      for (int i = 0; i < n + 2; ++i) {
        const bool guard = i == 0 || i == n + 1;
        const float want = guard ? x[i] : x[i] + y[i];
        if (bits(want) != bits(result[i]) &&
            !(!guard && std::isnan(want) && std::isnan(result[i]))) {
          std::fprintf(stderr,
                       "kernel %d n=%d index=%d expected %08x got %08x\n", k, n,
                       i, bits(want), bits(result[i]));
          return 1;
        }
      }
      CUDA(cuMemcpyDtoH(result.data(), dy, size));
      for (int i = 0; i < n + 2; ++i)
        if (bits(result[i]) != bits(y[i]))
          return 1;
    }
    std::fprintf(stderr, "n=%d parity PASS\n", n);
    if (!pairs || n < 256 || (n & (n - 1)))
      continue;
    // Aligned resident buffers for timing. D32 sets 1.0f exactly.
    a = dx;
    b = dy;
    CUDA(cuMemsetD32Async(b, bits(1.f), n, stream));
    const int batch = std::clamp((1 << 25) / n, 8, 256);
    for (int pair = -2; pair < pairs; ++pair) {
      double us[2];
      const int first = pair & 1;
      for (int k : {first, 1 - first}) {
        CUDA(cuMemsetD32Async(a, 0, n, stream));
        CUDA(cuEventRecord(start, stream));
        for (int i = 0; i < batch; ++i)
          launch(k);
        CUDA(cuEventRecord(stop, stream));
        CUDA(cuEventSynchronize(stop));
        float ms;
        CUDA(cuEventElapsedTime(&ms, start, stop));
        us[k] = ms * 1000. / batch;
        float last;
        CUDA(cuMemcpyDtoH(&last, a + 4 * (n - 1), 4));
        if (last != batch)
          return 1;
      }
      if (pair >= 0)
        std::printf("%d,%d,%d,%d,%.9g,%.9g\n", n, pair, first, batch, us[0],
                    us[1]);
    }
  }
  CUDA(cuMemFree(dx));
  CUDA(cuMemFree(dy));
  CUDA(cuEventDestroy(start));
  CUDA(cuEventDestroy(stop));
  CUDA(cuStreamDestroy(stream));
  for (auto m : module)
    CUDA(cuModuleUnload(m));
  CUDA(cuDevicePrimaryCtxRelease(device));
}
