#include "../driver.hpp"
#include <cstring>

// Compare the same initial state under both compilers. Exercise padded value
// rows, non-warp-aligned widths, grouped heads, and speculative no-write mode.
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
  for (int i : {0, 1})
    CUDA(cuModuleLoad(&mods[i], argv[i + 1]));
  std::mt19937 rng(918);
  for (unsigned kd : {17u, 128u})
    for (unsigned vd : {7u, 33u, 128u})
      for (unsigned tokens : {1u, 5u})
        for (unsigned write : {0u, 1u}) {
          bool scan = tokens > 1;
          if (!scan && !write)
            continue;
          if (scan && kd != 128)
            continue;
          unsigned heads = 6, group = 3, kw = kd * 2,
                   vs = vd * heads + (scan ? 11 : 0);
          unsigned lens[] = {heads * kd * vd,    tokens * kw,    tokens * kw,
                             tokens * vs,        tokens * heads, tokens * heads,
                             tokens * heads * vd};
          std::vector<float> inputs[7], ref[2];
          CUdeviceptr ptrs[7];
          for (int i = 0; i < 7; i++) {
            CUDA(cuMemAlloc(&ptrs[i], 4 * lens[i]));
            for (unsigned j = 0; j < lens[i]; j++)
              inputs[i].push_back(
                  i == 5 ? 0.93f : float(int(rng() % 2001) - 1000) * 0.0001f);
          }
          for (int k : {0, 1}) {
            for (int i = 0; i < 7; i++)
              CUDA(cuMemcpyHtoD(ptrs[i], inputs[i].data(), lens[i] * 4));
            CUfunction f;
            CUDA(cuModuleGetFunction(&f, mods[k],
                                     scan ? "qwen35_deltanet_recurrent_rows128"
                                          : "qwen35_deltanet_recurrent_step"));
            std::vector<void *> args;
            for (auto &ptr : ptrs)
              args.push_back(&ptr);
            if (!scan)
              args.push_back(&kd);
            args.push_back(&vd);
            args.push_back(&group);
            if (scan)
              for (auto ptr : {&tokens, &kw, &vs, &heads, &write})
                args.push_back(ptr);
            CUDA(cuLaunchKernel(f, heads, (vd + 31) / 32, 1, 32, 1, 1,
                                scan ? 0 : kd * 8, nullptr, args.data(),
                                nullptr));
            CUDA(cuCtxSynchronize());
            for (int i : {0, 6}) {
              std::vector<float> output(lens[i]);
              CUDA(cuMemcpyDtoH(output.data(), ptrs[i], 4 * lens[i]));
              if (i == 0 && !write && output != inputs[i])
                return 1;
              if (i == 6 && output == inputs[i])
                return 1;
              if (k == 0)
                ref[i / 6] = output;
              else if (std::memcmp(ref[i / 6].data(), output.data(),
                                   4 * lens[i]))
                return 1;
            }
          }
          for (auto ptr : ptrs)
            CUDA(cuMemFree(ptr));
          printf("kd=%u vd=%u tokens=%u write=%u PASS\n", kd, vd, tokens,
                 write);
        }
  for (auto m : mods)
    CUDA(cuModuleUnload(m));
  CUDA(cuDevicePrimaryCtxRelease(dev));
}
