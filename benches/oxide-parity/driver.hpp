#pragma once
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

inline void check(CUresult rc, const char *call) {
  if (rc == CUDA_SUCCESS)
    return;
  const char *message = nullptr;
  cuGetErrorString(rc, &message);
  std::fprintf(stderr, "%s: %d %s\n", call, rc, message ? message : "");
  std::exit(1);
}
#define CUDA(call) check((call), #call)

#include <string>
