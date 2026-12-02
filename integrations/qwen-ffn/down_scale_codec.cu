// Lossless ByteHinge scale conversion for validated native FP4 DOWN tiles.
#include <cuda_runtime.h>

extern "C" __global__ void cycle_down_scales(const unsigned char* src, unsigned char* dst, unsigned tiles, unsigned restore) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tiles * 32) return;
    const unsigned tile = i >> 5;
    const unsigned lane = i & 31;
    if (restore) {
        const unsigned char* packed = src + tile * 192;
        const unsigned hi = reinterpret_cast<const unsigned*>(packed)[lane];
        const unsigned lo = reinterpret_cast<const unsigned short*>(packed + 128)[lane];
        const unsigned twice = __byte_perm(lo, lo, 0x1100);
        reinterpret_cast<uint2*>(dst)[i] = make_uint2(
            (hi & 0x3f3f3f3fu) | 0x40404040u,
            ((hi >> 2) & 0x30303030u) | (twice & 0x000f000fu) | ((twice >> 4) & 0x0f000f00u) | 0x40404040u);
    } else {
        const uint2 q = reinterpret_cast<const uint2*>(src)[i];
        unsigned char* packed = dst + tile * 192;
        reinterpret_cast<unsigned*>(packed)[lane] = (q.x & 0x3f3f3f3fu) | ((q.y & 0x30303030u) << 2);
        const unsigned low = (q.y & 0x000f000fu) | ((q.y >> 4) & 0x00f000f0u);
        reinterpret_cast<unsigned short*>(packed + 128)[lane] = static_cast<unsigned short>(__byte_perm(low, 0, 0x20));
    }
}

