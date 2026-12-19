#include "../driver.hpp"
#include <cstdint>
#include <numeric>

struct Buffer {
  CUdeviceptr ptr;
  Buffer(size_t bytes) { CUDA(cuMemAlloc(&ptr, bytes)); }
  Buffer(const Buffer &) = delete;
  ~Buffer() { CUDA(cuMemFree(ptr)); }
  void put(const void *p, size_t bytes) { CUDA(cuMemcpyHtoD(ptr, p, bytes)); }
};

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  int pairs = std::stoi(argv[1]);
  int warps = std::stoi(argv[2]);
  if (warps < 1 || warps > 8 || pairs < 0)
    return 2;
  fprintf(stderr, "Matched warps per block %d\n", warps);
  CUDA(cuInit(0));
  CUdevice dev;
  CUDA(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  CUDA(cuDevicePrimaryCtxRetain(&ctx, dev));
  CUDA(cuCtxSetCurrent(ctx));
  CUstream stream;
  CUDA(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  CUevent begin, end;
  CUDA(cuEventCreate(&begin, 0));
  CUDA(cuEventCreate(&end, 0));
  CUmodule modules[3];
  CUfunction fn[3];
  const char *files[] = {"nvcc.ptx", "ptx/gemv.ptx", "read.ptx"};
  const char *names[] = {"tq2_0_add_mpgemm_tiled_i8_scaled", "gemv",
                         "read_stream"};
  for (int i = 0; i < 3; i++) {
    CUDA(cuModuleLoad(&modules[i], files[i]));
    CUDA(cuModuleGetFunction(&fn[i], modules[i], names[i]));
    int regs;
    CUDA(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn[i]));
    fprintf(stderr, "%s registers %d\n", names[i], regs);
  }
  auto time_us = [&](auto action) {
    CUDA(cuEventRecord(begin, stream));
    action();
    CUDA(cuEventRecord(end, stream));
    CUDA(cuEventSynchronize(end));
    float ms;
    CUDA(cuEventElapsedTime(&ms, begin, end));
    return ms * 1000.;
  };
  std::mt19937 rng(4090);
  puts("n,k,bytes,batch,pair,first,nvcc_us,oxide_us,read_gbs");
  // All timed shapes stream >=256 MiB through the same allocations per batch.
  for (auto [n, k] : std::vector<std::pair<int, int>>{{1, 4},
                                                      {7, 124},
                                                      {8, 128},
                                                      {9, 252},
                                                      {17, 256},
                                                      {31, 260},
                                                      {33, 508},
                                                      {37, 772},
                                                      {3840, 2560},
                                                      {13824, 2560},
                                                      {2560, 2560},
                                                      {4096, 4096},
                                                      {11008, 4096},
                                                      {4096, 11008},
                                                      {32768, 16384}}) {
    int m = 1, stride = ((k + 255) / 256) * 66;
    size_t bytes = size_t(n) * stride;
    bool timed = pairs && n >= 2560;
    int batch = timed ? ((1 << 28) + bytes - 1) / bytes : 1;
    size_t total = bytes * batch;
    std::vector<int8_t> a(k);
    for (auto &v : a)
      v = int(rng() % 255) - 127;
    std::vector<float> scales(n);
    for (auto &v : scales)
      v = (1 + rng() % 127) * 0.0031f;
    float act = 0.017f;
    // Independent CPU packing and dot product. A byte covers four values
    // 32 columns apart. The final two bytes of each block encode half(1).
    std::array<unsigned char, 81> codes{};
    for (int v = 0; v < 81; v++) {
      int t = v;
      for (int bit = 0; bit < 8; bit += 2) {
        codes[v] |= (t % 3) << bit;
        t /= 3;
      }
    }
    std::vector<unsigned char> weights(total);
    std::vector<float> expected(n);
    for (size_t row = 0; row < size_t(n) * batch; row++) {
      int sum = 0;
      auto p = weights.data() + row * stride;
      for (int b = 0; b < stride / 66; b++, p += 66) {
        for (int j = 0; j < 64; j++) {
          p[j] = codes[rng() % 81];
          if (row < size_t(n)) {
            for (int l = 0; l < 4; l++) {
              int col = b * 256 + (j / 32) * 128 + j % 32 + l * 32;
              if (col < k)
                sum += int(a[col]) * (int((p[j] >> (2 * l)) & 3) - 1);
            }
          }
        }
        p[64] = 0;
        p[65] = 60;
      }
      if (row < size_t(n))
        expected[row] = float(sum) * scales[row] * act;
    }
    Buffer da(k), dw(total), ds(n * 4), dc(4), out((n + 2) * 4),
        checksum(total / 128 + 4);
    da.put(a.data(), k);
    dw.put(weights.data(), total);
    ds.put(scales.data(), n * 4);
    dc.put(&act, 4);
    CUDA(cuCtxSynchronize());
    CUdeviceptr result = out.ptr + 4;
    auto launch = [&](int which, int index) {
      CUdeviceptr row = dw.ptr + index * bytes;
      void *args[] = {&da.ptr, &row, &ds.ptr, &dc.ptr, &result,
                      &m,      &n,   &k,      &stride};
      int block = warps;
      CUDA(cuLaunchKernel(fn[which], (n + block - 1) / block, 1, 1, block * 32,
                          1, 1, 0, stream, args, nullptr));
    };
    for (int which : {0, 1}) {
      CUDA(cuMemsetD32Async(out.ptr, 0xdeadbeef, n + 2, stream));
      launch(which, 0);
      CUDA(cuStreamSynchronize(stream));
      std::vector<unsigned> got(n + 2);
      CUDA(cuMemcpyDtoH(got.data(), out.ptr, (n + 2) * 4));
      if (got.front() != 0xdeadbeef || got.back() != 0xdeadbeef)
        return 1;
      for (int i = 0; i < n; i++)
        if (got[i + 1] != std::bit_cast<unsigned>(expected[i])) {
          fprintf(stderr, "kernel %d n=%d k=%d row=%d expected=%08x got=%08x\n",
                  which, n, k, i, std::bit_cast<unsigned>(expected[i]),
                  got[i + 1]);
          return 1;
        }
    }
    fprintf(stderr, "%dx%d bitwise PASS\n", n, k);
    if (!timed)
      continue;
    auto sweep = [&](int which) {
      if (which == 2) {
        void *args[] = {&dw.ptr, &checksum.ptr};
        CUDA(cuLaunchKernel(fn[2], total / 4096, 1, 1, 256, 1, 1, 0, stream,
                            args, nullptr));
      } else
        for (int j = 0; j < batch; j++)
          launch(which, j);
    };
    for (int i = -3; i < pairs; i++) {
      double times[3];
      for (int j = 0; j < 3; j++) {
        int which = ((i % 2 == 0 ? j : 2 - j) + (i + 4) / 2) % 3;
        times[which] = time_us([&] { sweep(which); });
      }
      if (i >= 0)
        printf("%d,%d,%zu,%d,%d,%d,%.9g,%.9g,%.9g\n", n, k, bytes, batch, i,
               ((i % 2 == 0 ? 0 : 2) + (i + 4) / 2) % 3, times[0] / batch, times[1] / batch,
               (total / 4096 * 4096) / (times[2] * 1000.));
    }
  }
  CUDA(cuEventDestroy(begin));
  CUDA(cuEventDestroy(end));
  CUDA(cuStreamDestroy(stream));
  for (auto mod : modules)
    CUDA(cuModuleUnload(mod));
  CUDA(cuDevicePrimaryCtxRelease(dev));
}
