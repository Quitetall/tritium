// Compile against Microsoft's pinned bitnet.cpp llama submodule.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <llama.h>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::vector<llama_token> prompt(6), expected(256);
  for (auto &v : prompt)
    if (!(std::cin >> v))
      return 2;
  for (auto &v : expected)
    if (!(std::cin >> v))
      return 2;
  llama_backend_init();
  auto params = llama_model_default_params();
  params.n_gpu_layers = 0;
  auto *model = llama_model_load_from_file(argv[1], params);
  if (!model)
    return 1;
  const auto vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  auto cfg = llama_context_default_params();
  cfg.n_ctx = 512;
  cfg.n_threads = cfg.n_threads_batch = 14;
  auto *ctx = llama_init_from_model(model, cfg);
  if (!ctx)
    return 1;
  using Clock = std::chrono::steady_clock;
  for (int rep = 0; rep < 4; ++rep) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const auto start = Clock::now();
    if (llama_decode(ctx, llama_batch_get_one(prompt.data(), prompt.size())))
      return 1;
    int matches = 0;
    auto argmax = [&] {
      auto *v = llama_get_logits_ith(ctx, -1);
      return llama_token(std::max_element(v, v + vocab) - v);
    };
    auto token = argmax();
    matches += token == expected[0];
    const auto begin = Clock::now();
    for (int i = 1; i < 256; ++i) {
      if (llama_decode(ctx, llama_batch_get_one(&token, 1)))
        return 1;
      token = argmax();
      matches += token == expected[i];
    }
    auto time = std::chrono::duration<double>(Clock::now() - begin).count();
    std::printf(
        "{\"rep\":%d,\"matches\":%d,\"prefill_us\":%.1f,\"decode_tps\":%.4f}\n",
        rep, matches,
        std::chrono::duration<double>(begin - start).count() * 1e6, 255 / time);
    std::fflush(stdout);
  }
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
}
