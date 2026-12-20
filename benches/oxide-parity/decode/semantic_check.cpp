#include "../driver.hpp"

// Run both modules with the same launch ABI. In-place operations start
// from the same rows. Out-of-place writes use distinct sentinel patterns.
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
  for (int i = 0; i < 2; i++)
    CUDA(cuModuleLoad(&modules[i], argv[i + 1]));
  std::mt19937 rng(700);
  for (unsigned cols : {4u, 32u, 260u, 512u, 4096u}) {
    unsigned rows = 5, count = rows * cols;
    std::vector<float> data(2 * count), weight(cols);
    for (auto &v : data)
      v = float(int(rng() % 8193) - 4096) / 357;
    for (auto &v : weight)
      v = float(int(rng() % 8193) - 4096) / 705;
    unsigned ids[] = {4, 1, 0, 3, 1};
    CUdeviceptr src, w, idx, x, y;
    CUDA(cuMemAlloc(&src, 8 * count));
    CUDA(cuMemAlloc(&w, 4 * cols));
    CUDA(cuMemAlloc(&idx, sizeof(ids)));
    CUDA(cuMemAlloc(&x, 4 * count));
    CUDA(cuMemAlloc(&y, 4 * count));
    CUDA(cuMemcpyHtoD(src, data.data(), 8 * count));
    CUDA(cuMemcpyHtoD(w, weight.data(), 4 * cols));
    CUDA(cuMemcpyHtoD(idx, ids, sizeof(ids)));
    auto compare = [&](const char *name, std::vector<void *> args,
                       unsigned grid, int outputs = 0) {
      std::vector<unsigned> result[2];
      for (int j = 0; j < 2; ++j) {
        CUfunction f;
        CUDA(cuModuleGetFunction(&f, modules[j], name));
        if (outputs) {
          CUDA(cuMemsetD32(x, 0x7fc00000 + j, count));
        } else {
          CUDA(cuMemcpyHtoD(x, data.data(), 4 * count));
        }
        if (outputs == 2)
          CUDA(cuMemsetD32(y, 0x7fc00000 + j, count));
        CUDA(cuLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, nullptr, args.data(),
                            nullptr));
        result[j].resize(outputs == 2 ? 2 * count : count);
        CUDA(cuMemcpyDtoH(result[j].data(), x, 4 * count));
        if (outputs == 2)
          CUDA(cuMemcpyDtoH(result[j].data() + count, y, 4 * count));
      }
      if (result[0] != result[1]) {
        auto i =
            std::mismatch(result[0].begin(), result[0].end(), result[1].begin())
                .first -
            result[0].begin();
        std::fprintf(stderr, "%s cols=%u at %td: %08x vs %08x\n", name, cols, i,
                     result[0][i], result[1][i]);
        std::exit(1);
      }
      std::printf("%s cols=%u PASS\n", name, cols);
    };
    unsigned grid = (count + 255) / 256;
    compare("semantic_decoder_dense_gather", {&src, &idx, &x, &cols, &count},
            grid, 1);
    float eps = 1e-5f;
    uint64_t seed = 0xf123456789abcdefULL, domain = 817;
    float norm = 0.5f;
    for (unsigned flag : {0u, 1u}) {
      compare("semantic_decoder_norm", {&x, &w, &cols, &eps, &flag}, rows);
      compare("semantic_basis_finish",
              {&x, &count, &cols, &norm, &flag, &seed, &domain}, grid);
    }
    compare("semantic_decoder_add", {&x, &src, &count}, grid);
    compare("semantic_decoder_bias", {&x, &w, &cols, &count}, grid);
    compare("semantic_decoder_relu2", {&x, &src, &count}, grid);
    unsigned heads = 2, dim = cols / heads, rotary = dim > 2 ? dim - 2 : dim,
             pairs = rows * heads * (rotary / 2);
    compare("semantic_decoder_rope", {&x, &src, &heads, &dim, &rotary, &pairs},
            (pairs + 255) / 256);
    compare("semantic_qwen_query_gate", {&src, &x, &y, &dim, &count}, grid, 2);
    compare("semantic_basis_sign", {&x, &count, &cols, &seed, &domain}, grid);
    pairs = count / 2;
    unsigned block = cols % 32 == 0 ? 32 : 4;
    for (unsigned width = 1; width < block; width *= 2)
      compare("semantic_basis_butterfly", {&x, &pairs, &cols, &block, &width},
              (pairs + 255) / 256);
    for (auto ptr : {src, w, idx, x, y})
      CUDA(cuMemFree(ptr));
  }
  // Compare recurrent state as well as output. These kernels evaluate
  // transcendental functions in device f32, so report their absolute error.
  for (unsigned steps : {1u, 7u, 31u}) {
    unsigned heads = 4, kv = 2, dim = (steps == 7 ? 64u : 32u), group = 2,
             width = 256, taps = 4, offset = 2;
    unsigned count = steps * heads * dim;
    float eps = 1e-5f, scale = 0.125f;
    std::vector<float> data(32768);
    for (auto &x : data)
      x = float(int(rng() % 2049) - 1024) / 2048;
    CUdeviceptr input, weights, state, out, invalid;
    for (auto ptr : {&input, &weights, &state, &out, &invalid})
      CUDA(cuMemAlloc(ptr, data.size() * 4));
    CUDA(cuMemcpyHtoD(input, data.data(), data.size() * 4));
    CUDA(cuMemcpyHtoD(weights, data.data(), data.size() * 4));
    auto run = [&](const char *name, std::vector<void *> args, unsigned blocks,
                   unsigned shared, unsigned len, unsigned state_len,
                   bool inplace) {
      std::vector<float> result[2];
      for (int j = 0; j < 2; ++j) {
        CUfunction f;
        CUDA(cuModuleGetFunction(&f, modules[j], name));
        CUDA(cuMemsetD32(invalid, 0, 1));
        CUDA(cuMemcpyHtoD(state, data.data(), data.size() * 4));
        if (inplace) {
          CUDA(cuMemcpyHtoD(out, data.data(), len * 4));
        } else {
          CUDA(cuMemsetD32(out, 0x7fc00000 + j, len));
        }
        CUDA(cuLaunchKernel(f, blocks, 1, 1, 256, 1, 1, shared, nullptr,
                            args.data(), nullptr));
        result[j].resize(len + state_len);
        CUDA(cuMemcpyDtoH(result[j].data(), out, len * 4));
        if (state_len)
          CUDA(cuMemcpyDtoH(result[j].data() + len, state, state_len * 4));
        unsigned flag;
        CUDA(cuMemcpyDtoH(&flag, invalid, 4));
        if (flag)
          std::exit(1);
      }
      float worst = 0;
      for (unsigned i = 0; i < len + state_len; ++i) {
        float err = std::abs(result[0][i] - result[1][i]);
        if (!std::isfinite(err) || err > 1e-5f) {
          std::fprintf(stderr, "%s steps=%u i=%u %g vs %g\n", name, steps, i,
                       result[0][i], result[1][i]);
          std::exit(1);
        }
        worst = std::max(worst, err);
      }
      std::printf("%s steps=%u max_abs=%g PASS\n", name, steps, worst);
    };
    run("semantic_qwen_attention_gate", {&out, &input, &count},
        (count + 255) / 256, 0, count, 0, true);
    run("semantic_swiglu", {&out, &input, &invalid, &count},
        (count + 255) / 256, 0, count, 0, true);
    run("semantic_delta_convolution",
        {&input, &weights, &state, &out, &width, &taps, &steps}, 1, 0,
        steps * width, width * taps, false);
    run("semantic_causal_attention",
        {&input, &weights, &weights, &out, &heads, &kv, &dim, &offset, &scale},
        steps * heads, 259 * 4, count, 0, false);
    run("semantic_delta_mixer",
        {&input, &weights, &weights, &weights, &weights, &weights, &weights,
         &state, &out, &heads, &dim, &dim, &group, &steps, &scale, &eps},
        heads, (3 * dim + 3) * 4, count, heads * dim * dim, false);
    for (auto ptr : {input, weights, state, out, invalid})
      CUDA(cuMemFree(ptr));
  }
  for (auto m : modules)
    CUDA(cuModuleUnload(m));
  CUDA(cuDevicePrimaryCtxRelease(dev));
}
