// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "src/xnnpack/microparams.h"

#if defined(_WIN32)
#include <malloc.h>
#endif

extern "C" {
#if defined(QC2W_STATIC_QUANTIZATION)
using Qc2wKernel = void(size_t, size_t, size_t, const int8_t*, size_t,
                       const void*, int8_t*, size_t, size_t,
                       const xnn_qs8_qc8w_conv_minmax_params*);
Qc2wKernel xnn_qs8_qc2w_gemm_minmax_fp32_ukernel_1x8c8__avx2_madd;
#else
using Qc2wKernel = void(size_t, size_t, size_t, const int8_t*, size_t,
                       const void*, float*, size_t, size_t,
                       const xnn_f32_minmax_params*, const float*,
                       const xnn_qd8_quantization_params*);
Qc2wKernel xnn_qd8_f32_qc2w_gemm_minmax_ukernel_1x8c8__avx2_madd;
#endif
Qc2wKernel litert_lm_coffeelake_qc2w_probe;
}

namespace {

void* AlignedAlloc(size_t bytes, size_t alignment) {
#if defined(_WIN32)
  return _aligned_malloc(bytes, alignment);
#else
  void* data = nullptr;
  return posix_memalign(&data, alignment, bytes) == 0 ? data : nullptr;
#endif
}

void AlignedFree(void* data) {
#if defined(_WIN32)
  _aligned_free(data);
#else
  std::free(data);
#endif
}

#if defined(QC2W_STATIC_QUANTIZATION)
using Output = int8_t;
constexpr auto* kBaseline =
    xnn_qs8_qc2w_gemm_minmax_fp32_ukernel_1x8c8__avx2_madd;
constexpr size_t kHeaderBytes = 32;
constexpr size_t kTileOverhead = 64;
constexpr xnn_qs8_qc8w_conv_minmax_params kClamp = {{-7, -120, 123}};
#else
using Output = float;
constexpr auto* kBaseline =
    xnn_qd8_f32_qc2w_gemm_minmax_ukernel_1x8c8__avx2_madd;
constexpr size_t kHeaderBytes = 64;
constexpr size_t kTileOverhead = 128;
constexpr xnn_f32_minmax_params kClamp = {{-1.0e10f, 1.0e10f}};
constexpr xnn_qd8_quantization_params kQuantization = {-11, 0.013f};
#endif
constexpr auto* kOptimized = litert_lm_coffeelake_qc2w_probe;

size_t PackedBytes(size_t channels, size_t width) {
  return ((channels + 7) / 8) * (kTileOverhead + ((width + 31) / 32) * 64);
}

void FillPackedWeights(uint8_t* data, size_t channels, size_t width,
                       std::mt19937& rng, int fill) {
  const size_t block_bytes = ((width + 31) / 32) * 64;
  for (size_t tile = 0; tile < (channels + 7) / 8; ++tile) {
    auto* sums = reinterpret_cast<int32_t*>(data);
    auto* scales = reinterpret_cast<float*>(data + kHeaderBytes + block_bytes);
    for (size_t lane = 0; lane < 8; ++lane) {
      sums[lane] = static_cast<int>(rng() % 1200) - 600;
#if defined(QC2W_STATIC_QUANTIZATION)
      scales[lane] = fill < 0 ? 0.00001f * (1 + rng() % 100)
                              : 0.000003f * (1 + lane);
#else
      auto* zero_points = reinterpret_cast<float*>(data + 32);
      auto* biases = scales + 8;
      zero_points[lane] = static_cast<int>(rng() % 4) - 2;
      scales[lane] = 0.01f * (1 + rng() % 100);
      biases[lane] = 0.01f * (rng() % 10);
#endif
    }
    for (size_t i = 0; i < block_bytes; ++i) {
      data[kHeaderBytes + i] = fill < 0 ? static_cast<uint8_t>(rng()) : fill;
    }
    data += kTileOverhead + block_bytes;
  }
}

void Run(Qc2wKernel* kernel, size_t channels, size_t width,
         const int8_t* input, const uint8_t* weights, Output* output,
         [[maybe_unused]] const float* row_sum) {
#if defined(QC2W_STATIC_QUANTIZATION)
  kernel(1, channels, width, input, 0, weights, output, 0, 8, &kClamp);
#else
  kernel(1, channels, width, input, 0, weights, output, 0, 8 * sizeof(float),
         &kClamp, row_sum, &kQuantization);
#endif
}

}  // namespace

int main(int argc, char** argv) {
  // --check-only runs the bitwise comparison and skips the timing loop.
  const bool check_only =
      argc > 1 && std::strcmp(argv[1], "--check-only") == 0;
  std::mt19937 rng(8700);
  constexpr size_t kChannels = 4096;
  constexpr size_t kWidth = 4096;
  constexpr size_t kShards = 16;
  const size_t shard_bytes = PackedBytes(kChannels, kWidth);
  std::unique_ptr<uint8_t, decltype(&AlignedFree)> weights(
      static_cast<uint8_t*>(AlignedAlloc(kShards * shard_bytes, 64)),
      &AlignedFree);
  if (!weights) return EXIT_FAILURE;

  // The XNNPACK kernel can read up to seven extra input bytes at a tail.
  std::vector<int8_t> input(kWidth + 32);
  using OutputBits = std::array<std::byte, sizeof(Output)>;
  std::vector<Output> reference(kChannels), output(kChannels);
  size_t comparisons = 0;
  for (int fill : {-1, 0, 255}) {
    for (int value : {-128, 127}) {
      for (auto& x : input) x = fill < 0 ? static_cast<int8_t>(rng()) : value;
      for (size_t channels : {1, 5, 8, 9, 16, 17, 4096}) {
        for (size_t width : {1, 8, 9, 16, 17, 24, 32, 65, 128, 255, 256,
                             257, 2304, 4096}) {
          FillPackedWeights(weights.get(), channels, width, rng, fill);
          float row_sum = 0;
          for (size_t i = 0; i < width; ++i) row_sum += input[i];
          Run(kBaseline, channels, width, input.data(), weights.get(),
              reference.data(), &row_sum);
          Run(kOptimized, channels, width, input.data(), weights.get(),
              output.data(), &row_sum);
          for (size_t i = 0; i < channels; ++i) {
            if (std::bit_cast<OutputBits>(output[i]) !=
                std::bit_cast<OutputBits>(reference[i])) {
              std::fprintf(stderr, "Mismatch at n=%zu k=%zu output=%zu\n",
                           channels, width, i);
              return EXIT_FAILURE;
            }
            ++comparisons;
          }
        }
      }
    }
  }
  std::printf("Bitwise comparisons passed: %zu\n", comparisons);
  if (check_only) return EXIT_SUCCESS;
  std::puts("kernel,working_set_mib,trial,gb_s");
  for (size_t shard_count : {size_t{1}, kShards}) {
    for (size_t shard = 0; shard < shard_count; ++shard) {
      FillPackedWeights(weights.get() + shard * shard_bytes, kChannels, kWidth,
                        rng, -1);
    }
    float row_sum = 0;
    for (size_t i = 0; i < kWidth; ++i) {
      input[i] = static_cast<int8_t>(rng());
      row_sum += input[i];
    }
    constexpr std::array<Qc2wKernel*, 2> kernels = {kBaseline, kOptimized};
    constexpr size_t kIterations = 80;
    for (int trial = 0; trial < 7; ++trial) {
      for (size_t offset = 0; offset < kernels.size(); ++offset) {
        const size_t index = (trial + offset) % kernels.size();
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < kIterations; ++i) {
          Run(kernels[index], kChannels, kWidth, input.data(),
              weights.get() + (i % shard_count) * shard_bytes, output.data(),
              &row_sum);
        }
        const std::chrono::duration<double> elapsed =
            std::chrono::steady_clock::now() - start;
        std::printf("%s,%.3f,%d,%.3f\n", index ? "optimized" : "baseline",
                    shard_count * shard_bytes / 1048576.0, trial,
                    kIterations * shard_bytes * 1.0e-9 / elapsed.count());
      }
    }
  }
}
