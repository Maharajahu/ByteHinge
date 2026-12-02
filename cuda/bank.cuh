#pragma once
#include <cuda_runtime.h>

using byte = unsigned char;
constexpr unsigned Full = 0xffffffffu;
constexpr unsigned Groups = 85, Steps = 2048, Slots = 4096;

// Relative byte addresses for the frozen archive and native output arenas.
struct Bank { unsigned source, first, second, kind, tiles_k, bias; };

__device__ __forceinline__ void make_table(const byte* archive, unsigned* table) {
    const auto* cdf = reinterpret_cast<const unsigned short*>(archive + 32);
    for (unsigned i = threadIdx.x; i < Slots; i += blockDim.x) {
        unsigned s = 0;
        #pragma unroll
        for (unsigned bit = 128; bit; bit >>= 1)
            if (cdf[s + bit] <= i) s += bit;
        table[i] = s | (unsigned(cdf[s+1] - cdf[s] - 1) << 8) | ((i - cdf[s]) << 20);
    }
}
