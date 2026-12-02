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
// Each wire tile holds 64 gate rows and 64 up rows for one 64-element K tile.
constexpr unsigned gu_ktiles = 80;
constexpr unsigned gu_tiles = 272 * gu_ktiles;

extern "C" __global__ void ffn_gu_alias(const uint4* gate_codes, const uint4* up_codes,
        const uint2* gate_scales, const uint2* up_scales, uint4* scratch, unsigned unpack) {
    const unsigned wire_tile = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const unsigned column = (wire_tile / (4 * gu_ktiles)) * 4 + (wire_tile & 3);
    const unsigned kt = (wire_tile >> 2) % gu_ktiles;
    const unsigned stock_tile = column * gu_ktiles + kt;

    // A 128-column tile alternates groups of eight gate/up outputs.
    const unsigned group8 = lane >> 4;
    const unsigned bank = group8 & 1;
    const unsigned stock_word = stock_tile * 128 + (group8 >> 1) * 16 + (lane & 15);
    const unsigned packed_word = wire_tile * 256 + lane;
    constexpr unsigned half_codes = gu_tiles * 128;
    if (unpack) {
        const uint4* half = packed_word < half_codes ? gate_codes : up_codes;
        const unsigned local = packed_word < half_codes ? packed_word : packed_word - half_codes;
        scratch[bank * half_codes + stock_word] = reorder4<true>(half[local]);
    } else {
        scratch[packed_word] = reorder4<false>((bank ? up_codes : gate_codes)[stock_word]);
    }

    if (lane >= 64) return;
    // Each octet contributes one uint32 and one uint16. Interleaving swaps
    // the bank at four-octet granularity in both parts of the wire tile.
    const unsigned sid=lane>>5, pair=lane&31;
    const unsigned packed_lane=((pair>>2)*2+sid)*4+(pair&3);
    auto* scale_tmp=reinterpret_cast<unsigned char*>(scratch+2*half_codes);
    if (!unpack) {
        const uint2 v=(sid?up_scales:gate_scales)[stock_tile*32+pair];
        auto* tile=scale_tmp+wire_tile*384;
        reinterpret_cast<unsigned*>(tile)[packed_lane]=(v.x&0x3f3f3f3fu)|((v.y&0x30303030u)<<2);
        const unsigned t=(v.y&0x000f000fu)|((v.y>>4)&0x00f000f0u);
        reinterpret_cast<unsigned short*>(tile+256)[packed_lane]=static_cast<unsigned short>(__byte_perm(t,0,0x20));
    } else {
        constexpr unsigned half_tiles=gu_tiles/2;
        const auto* src=reinterpret_cast<const unsigned char*>(wire_tile<half_tiles?gate_scales:up_scales);
        const auto* tile=src+(wire_tile%half_tiles)*384;
        const unsigned a=reinterpret_cast<const unsigned*>(tile)[packed_lane];
        const unsigned b=reinterpret_cast<const unsigned short*>(tile+256)[packed_lane];
        const unsigned dup=__byte_perm(b,b,0x1100);
        reinterpret_cast<uint2*>(scale_tmp)[(sid*gu_tiles+stock_tile)*32+pair]=make_uint2(
             (a&0x3f3f3f3fu)|0x40404040u,
             ((a>>2)&0x30303030u)|(dup&0x000f000fu)|((dup>>4)&0x0f000f00u)|0x40404040u);
    }
}
