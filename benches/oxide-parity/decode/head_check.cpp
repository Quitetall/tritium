#include "../driver.hpp"

// Compare two decode bundles on the same finite inputs. Interleave event
// batches to control for clock drift. No transfers inside the timed region.
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  CUDA(cuInit(0));
  CUdevice dev;
  CUDA(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  CUDA(cuDevicePrimaryCtxRetain(&ctx, dev));
  CUDA(cuCtxSetCurrent(ctx));
  CUmodule mods[2];
  CUfunction functions[2];
  CUevent begin, end;
  CUDA(cuEventCreate(&begin, 0));
  CUDA(cuEventCreate(&end, 0));
  for (int i : {0, 1}) {
    CUDA(cuModuleLoad(&mods[i], argv[i + 1]));
    CUDA(cuModuleGetFunction(&functions[i], mods[i], "lm_head_warp_f16"));
  }
  int vocab = 128256;
  std::mt19937 rng(450);
  std::puts("width,pair,prior_us,candidate_us");
  for (int width : {768, 2560}) {
    std::vector<float> hidden(width);
    for (auto &x : hidden)
      x = (int(rng() % 20001) - 10000) * 0.0001f;
    CUdeviceptr h, table, out;
    CUDA(cuMemAlloc(&h, width * 4));
    CUDA(cuMemcpyHtoD(h, hidden.data(), width * 4));
    CUDA(cuMemAlloc(&table, size_t(width) * vocab * 2));
    CUDA(cuMemAlloc(&out, vocab * 4));
    std::vector<unsigned short> chunk(width * 256);
    for (int row = 0; row < vocab; row += 256) {
      for (auto &x : chunk)
        x = (rng() & 0x8000) | (rng() % 0x4000);
      CUDA(cuMemcpyHtoD(table + size_t(row) * width * 2, chunk.data(),
                        chunk.size() * 2));
    }
    void *args[] = {&h, &table, &width, &vocab, &out};
    auto launch = [&](int i) {
      CUDA(cuLaunchKernel(functions[i], vocab / 8, 1, 1, 256, 1, 1, 0, nullptr,
                          args, nullptr));
    };
    std::vector<unsigned> bits[2];
    for (int i : {0, 1}) {
      CUDA(cuMemsetD32(out, 0x7fc00000u + i, vocab));
      launch(i);
      bits[i].resize(vocab);
      CUDA(cuMemcpyDtoH(bits[i].data(), out, vocab * 4));
    }
    if (bits[0] != bits[1]) {
      std::fprintf(stderr, "logits differ at width %d\n", width);
      return 1;
    }
    for (int pair = -4; pair < 40; pair++) {
      float us[2];
      for (int j : {0, 1}) {
        int i = j ^ (pair & 1);
        CUDA(cuEventRecord(begin, nullptr));
        for (int r = 0; r < 16; r++)
          launch(i);
        CUDA(cuEventRecord(end, nullptr));
        CUDA(cuEventSynchronize(end));
        float ms;
        CUDA(cuEventElapsedTime(&ms, begin, end));
        us[i] = ms * 1000 / 16;
      }
      if (pair >= 0)
        std::printf("%d,%d,%.4f,%.4f\n", width, pair, us[0], us[1]);
    }
    for (auto ptr : {h, table, out})
      CUDA(cuMemFree(ptr));
  }
  CUDA(cuEventDestroy(begin));
  CUDA(cuEventDestroy(end));
  for (auto mod : mods)
    CUDA(cuModuleUnload(mod));
  CUDA(cuDevicePrimaryCtxRelease(dev));
}
