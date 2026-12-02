#include <cuda_runtime.h>
template<bool inverse>
__device__ __forceinline__ unsigned reorder(unsigned x) {
    const unsigned a=x&255, b=(x>>8)&255, c=(x>>16)&255, d=x>>24;
    if constexpr(inverse) {
        return ((a&15)|((b&15)<<4)) | (((c&15)|((d&15)<<4))<<8)
             | (((a>>4)|(b&240))<<16) | (((c>>4)|(d&240))<<24);
    }
    return ((a&15)|((c&15)<<4)) | (((a>>4)|(c&240))<<8)
         | (((b&15)|((d&15)<<4))<<16) | (((b>>4)|(d&240))<<24);
}
template<bool inverse>
__device__ __forceinline__ uint4 reorder4(uint4 w) {
    return make_uint4(reorder<inverse>(w.x),reorder<inverse>(w.y),reorder<inverse>(w.z),reorder<inverse>(w.w));
}
extern "C" __global__ void pair_down_bank(const uint4* input,uint4* output,unsigned count,unsigned inverse) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) { uint4 v=input[i]; output[i]=inverse ? reorder4<true>(v) : reorder4<false>(v); }
}
