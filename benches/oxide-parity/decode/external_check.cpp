#include "../driver.hpp"

// Compare both training images with the same buffers and launch geometry.
// Outputs start with different sentinels to detect missing stores.
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  CUDA(cuInit(0));
  CUdevice dev;
  CUcontext ctx;
  CUDA(cuDeviceGet(&dev, 0));
  CUDA(cuDevicePrimaryCtxRetain(&ctx, dev));
  CUDA(cuCtxSetCurrent(ctx));
  CUmodule modules[2];
  for (int j = 0; j < 2; ++j)
    CUDA(cuModuleLoad(&modules[j], argv[j + 1]));
  std::mt19937 rng(700);
  for (int k : {1, 127, 128, 257, 512}) {
    int m = 5, n = 13, rb = (k + 255) / 256 * 66;
    std::vector<CUdeviceptr> allocations;
    auto alloc = [&](size_t size) {
      CUdeviceptr ptr;
      CUDA(cuMemAlloc(&ptr, size));
      allocations.push_back(ptr);
      return ptr;
    };
    auto data = [&](int count, bool half) {
      std::vector<float> x(count);
      std::vector<_Float16> h(count);
      for (int j = 0; j < count; ++j) {
        x[j] = float(int(rng() % 257) - 128) / 64;
        h[j] = static_cast<_Float16>(x[j]);
      }
      size_t size = count * (half ? 2 : 4);
      auto p = alloc(size);
      if (half) {
        CUDA(cuMemcpyHtoD(p, h.data(), size));
      } else {
        CUDA(cuMemcpyHtoD(p, x.data(), size));
      }
      return p;
    };
    auto scales = alloc(n * 4);
    float scale[] = {0, 1, -1, 0.5f, 0.25f, 0.1f, 1e-7f, 2, 1, 1, 1, 1, 1};
    CUDA(cuMemcpyHtoD(scales, scale, sizeof(scale)));
    for (bool half : {false, true}) {
      std::string suffix = half ? "_f16" : "";
      int bytes = half ? 2 : 4;
      auto master = data(n * k, half), input = data(m * k, half),
           g = data(m * n, half), bias = data(n, half);
      auto packed = alloc(n * rb), out = alloc(n * k * 4 + m * n * 4);
      auto compare = [&](std::string name, CUdeviceptr dest, int size,
                         int count, std::vector<void *> args,
                         bool tiled = false) {
        std::vector<unsigned char> results[2];
        for (int j = 0; j < 2; ++j) {
          CUfunction fn;
          CUDA(cuModuleGetFunction(&fn, modules[j], name.c_str()));
          CUDA(cuMemsetD8(dest, 0xaa + j, size));
          CUDA(cuLaunchKernel(fn, tiled ? (n + 7) / 8 : (count + 255) / 256,
                              tiled ? m : 1, 1, 256, 1, 1, tiled ? k * 4 : 0,
                              nullptr, args.data(), nullptr));
          results[j].resize(size);
          CUDA(cuMemcpyDtoH(results[j].data(), dest, size));
        }
        if (results[0] != results[1]) {
          auto i = std::mismatch(results[0].begin(), results[0].end(),
                                 results[1].begin())
                       .first -
                   results[0].begin();
          std::fprintf(stderr, "%s k=%d byte %td: %02x vs %02x\n", name.c_str(),
                       k, i, results[0][i], results[1][i]);
          std::exit(1);
        }
        std::printf("%s k=%d PASS\n", name.c_str(), k);
      };
      compare("tq2_pack_from_master_scale" + suffix, packed, n * rb, n,
              {&master, &scales, &packed, &n, &k, &rb});
      for (CUdeviceptr b : {bias, CUdeviceptr(0)}) {
        std::vector<void *> args = {&input, &packed, &scales, &b, &out,
                                    &m,     &n,      &k,      &rb};
        compare("tq2_projected_linear_forward" + suffix, out, m * n * bytes,
                m * n, args);
        compare(half ? "tq2_0_add_mpgemm_tiled_f16_bias"
                     : "tq2_0_add_mpgemm_tiled_f32_bias",
                out, m * n * bytes, m * n, args, true);
      }
      compare("tq2_projected_grad_a" + suffix, out, m * k * bytes, m * k,
              {&g, &packed, &scales, &out, &m, &n, &k, &rb});
      compare("linear_grad_master_ste" + suffix, out, n * k * bytes, n * k,
              {&g, &input, &master, &scales, &out, &m, &n, &k});
      if (half) {
        auto fp = data(n * k, false);
        compare("linear_grad_master_ste_autocast", out, n * k * 4, n * k,
                {&g, &input, &fp, &scales, &out, &m, &n, &k});
      }
      compare("bias_backward" + suffix, out, n * bytes, n, {&g, &out, &m, &n});
    }
    for (auto ptr : allocations)
      CUDA(cuMemFree(ptr));
  }
  for (auto mod : modules)
    CUDA(cuModuleUnload(mod));
  CUDA(cuDevicePrimaryCtxRelease(dev));
}
