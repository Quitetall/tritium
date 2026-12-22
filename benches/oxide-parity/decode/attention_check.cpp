#include "../driver.hpp"

// Compare fused attention against the previous split Oxide bundle.
// Include both model geometries, value load tails, and multiple CTA strides.
int main(int argc, char **argv) {
  const bool sweep = argc == 4 && std::string(argv[3]) == "long";
  const bool tiled = sweep || (argc == 4 && std::string(argv[3]) == "tiled");
  if (!tiled && argc != 3 && (argc != 4 || std::string(argv[3]) != "time"))
    return 2;
  CUDA(cuInit(0));
  CUdevice dev;
  CUDA(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  CUDA(cuDevicePrimaryCtxRetain(&ctx, dev));
  CUDA(cuCtxSetCurrent(ctx));
  CUmodule prior, candidate;
  CUDA(cuModuleLoad(&prior, argv[1]));
  CUDA(cuModuleLoad(&candidate, argv[2]));
  CUfunction score, reduce, fused;
  CUDA(cuModuleGetFunction(&score, prior, "gqa_attention_scores_g"));
  CUDA(cuModuleGetFunction(&reduce, prior, "gqa_attention_reduce_g"));
  CUDA(cuModuleGetFunction(&fused, candidate, "attention_exact"));
  CUfunction transposed, refresh;
  if (tiled) {
    CUDA(cuModuleGetFunction(&transposed, candidate, "attention_tiled"));
    CUDA(cuModuleGetFunction(&refresh, candidate, "refresh_keys"));
  }
  std::mt19937 rng(500);
  int cap = 4096;
  for (int dim : {64, 128}) {
    int nkv = dim == 64 ? 3 : 5, nh = nkv * 4;
    float scale = 1.0f / std::sqrt(float(dim));
    auto random_input = [&](int count) {
      std::vector<float> data(count);
      for (auto &v : data)
        v = float(int(rng() % 8193) - 4096) / 1024;
      CUdeviceptr ptr;
      CUDA(cuMemAlloc(&ptr, data.size() * 4));
      CUDA(cuMemcpyHtoD(ptr, data.data(), data.size() * 4));
      return ptr;
    };
    auto q = random_input(nh * dim), k = random_input(cap * nkv * dim),
         v = random_input(cap * nkv * dim);
    CUdeviceptr ctrl, scores, ref, result;
    CUDA(cuMemAlloc(&ctrl, 16));
    CUDA(cuMemAlloc(&scores, cap * nh * 4));
    CUDA(cuMemAlloc(&ref, nh * dim * 4));
    CUDA(cuMemAlloc(&result, nh * dim * 4));
    void *s[] = {&q, &k, &scores, &ctrl, &cap, &nh, &nkv, &dim, &scale};
    void *r[] = {&v, &scores, &ref, &ctrl, &cap, &nh, &nkv, &dim};
    CUdeviceptr proj, gate;
    CUDA(cuMemAlloc(&proj, 2560 * 512));
    CUDA(cuMemAlloc(&gate, 13824 * 512));
    CUdeviceptr mirror = 0;
    const bool use_tiles = tiled && dim == 128;
    if (use_tiles) {
      CUDA(cuMemAlloc(&mirror, cap * 640 * 4));
      int start = 0;
      for (int end : {5, 31, 32, 33, 522, cap}) {
        void *args[] = {&k, &mirror, &start, &end};
        CUDA(cuLaunchKernel(refresh, ((end - start) * 640 + 255) / 256, 1, 1,
                            256, 1, 1, 0, nullptr, args, nullptr));
        start = end;
      }
    }
    void *f[] = {&q,   &k,     &v,    &result, &ctrl,  &nkv,
                 &dim, &scale, &proj, &gate,   &mirror};
    for (int n : {1,   7,   8,   9,   31,   32,   33,   39,   40,  63,
                  64,  65,  95,  96,  97,   127,  128,  129,  255, 256,
                  257, 511, 512, 513, 1024, 1025, 2048, 4095, 4096}) {
      for (int columns : {0, 32, 64, 128}) {
        if (dim == 64 && columns != 0)
          continue;
        int control[] = {0, n - 1, n - 1, columns};
        CUDA(cuMemcpyHtoD(ctrl, control, sizeof(control)));
        CUDA(cuMemsetD32(ref, 0x7fc00000, nh * dim));
        CUDA(cuMemsetD32(result, 0x7fc00001, nh * dim));
        CUDA(cuLaunchKernel(score, nh, cap / 32, 1, 32, 1, 1, 0, nullptr, s,
                            nullptr));
        CUDA(cuLaunchKernel(reduce, nh, 1, 1, 128, 1, 1, cap * 4, nullptr, r,
                            nullptr));
        CUDA(cuLaunchKernel(use_tiles ? transposed : fused,
                            nh * (dim / 32) + (dim == 128 ? 64 : 0), 1, 1, 256,
                            1, 1, cap * 4, nullptr, f, nullptr));
        std::vector<unsigned> a(nh * dim), b(nh * dim);
        CUDA(cuMemcpyDtoH(a.data(), ref, a.size() * 4));
        CUDA(cuMemcpyDtoH(b.data(), result, b.size() * 4));
        if (a != b) {
          auto i =
              std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin();
          std::fprintf(stderr, "dim=%d n=%d at %td: %08x vs %08x\n", dim, n, i,
                       a[i], b[i]);
          return 1;
        }
        if (sweep && dim == 128 && n >= 512 && (n & (n - 1)) == 0) {
          CUevent start, end;
          CUDA(cuEventCreate(&start, 0));
          CUDA(cuEventCreate(&end, 0));
          for (int round = 0; round < 6; ++round) {
            for (int turn = 0; turn < 2; ++turn) {
              bool tile = (round + turn) % 2;
              CUDA(cuEventRecord(start, nullptr));
              for (int rep = 0; rep < 128; ++rep)
                CUDA(cuLaunchKernel(tile ? transposed : fused, nh * 4 + 64, 1,
                                    1, 256, 1, 1, cap * 4, nullptr, f,
                                    nullptr));
              CUDA(cuEventRecord(end, nullptr));
              CUDA(cuEventSynchronize(end));
              float ms;
              CUDA(cuEventElapsedTime(&ms, start, end));
              CUDA(cuMemcpyDtoH(b.data(), result, b.size() * 4));
              if (a != b)
                return 1;
              std::printf("long %d %d %d %d %.5f\n", n, columns, round,
                          int(tile), ms * 1000 / 128);
            }
          }
          CUDA(cuEventDestroy(start));
          CUDA(cuEventDestroy(end));
        }
        if (!tiled && columns == 0 && argc == 4 && dim == 128 && n <= 257) {
          CUevent start, end;
          CUDA(cuEventCreate(&start, 0));
          CUDA(cuEventCreate(&end, 0));
          CUDA(cuEventRecord(start, nullptr));
          for (int rep = 0; rep < 512; ++rep)
            CUDA(cuLaunchKernel(fused, nh * (dim / 32) + 64, 1, 1, 256, 1, 1,
                                cap * 4, nullptr, f, nullptr));
          CUDA(cuEventRecord(end, nullptr));
          CUDA(cuEventSynchronize(end));
          float ms;
          CUDA(cuEventElapsedTime(&ms, start, end));
          std::printf("time %d %.4f us\n", n, ms * 1000 / 512);
          CUDA(cuEventDestroy(start));
          CUDA(cuEventDestroy(end));
        }
        std::printf("dim=%d n=%d columns=%d PASS\n", dim, n, columns);
      }
    }
    if (mirror)
      CUDA(cuMemFree(mirror));
    for (auto ptr : {q, k, v, ctrl, scores, ref, result, proj, gate})
      CUDA(cuMemFree(ptr));
  }
  CUDA(cuModuleUnload(candidate));
  CUDA(cuModuleUnload(prior));
  CUDA(cuDevicePrimaryCtxRelease(dev));
}
