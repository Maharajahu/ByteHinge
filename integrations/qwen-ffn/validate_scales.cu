#include <cuda_runtime.h>
extern "C" __global__ void wh_encode_scales(const unsigned char *src, unsigned char *out, unsigned *bad, unsigned tiles) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= tiles*32) return;
    const unsigned tile=i/32, ix=i%32;
    const uint2 q=reinterpret_cast<const uint2*>(src)[i];
    if (((q.x & 0xc0c0c0c0u)!=0x40404040u) || ((q.y & 0xc0c0c0c0u)!=0x40404040u)) atomicOr(bad,1u);
    unsigned char *p=out+tile*192;
    reinterpret_cast<unsigned*>(p)[ix]=(q.x&0x3f3f3f3fu)|((q.y&0x30303030u)<<2);
    const unsigned t=(q.y&0x000f000fu)|((q.y>>4)&0x00f000f0u);
    reinterpret_cast<unsigned short*>(p+128)[ix]=static_cast<unsigned short>(__byte_perm(t,0,0x20));
}

