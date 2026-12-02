__device__ __forceinline__ uint2 transpose8(unsigned low, unsigned high, unsigned lane) {
    const unsigned sel1 = (lane & 1) ? 0x3715 : 0x6240;
    low  = __byte_perm(low,  __shfl_xor_sync(Full, low,  1), sel1);
    high = __byte_perm(high, __shfl_xor_sync(Full, high, 1), sel1);
    const unsigned sel2 = (lane & 2) ? 0x3276 : 0x5410;
    low  = __byte_perm(low,  __shfl_xor_sync(Full, low,  2), sel2);
    high = __byte_perm(high, __shfl_xor_sync(Full, high, 2), sel2);
    const unsigned exchange = __shfl_xor_sync(Full, (lane & 4) ? low : high, 4);
    return (lane & 4) ? make_uint2(exchange, high) : make_uint2(low, exchange);
}

__device__ __forceinline__ void write_octet(uint2 v, unsigned tile, unsigned octet,
                                             const Bank& b, const byte* bias, byte* dest) {
    if (bias) {
        const unsigned row = (b.kind == 1 || b.kind == 2 ? tile / 80 : tile / 272) * 64 + octet * 2;
        v.x = __vadd4(v.x, unsigned(bias[row]) * 0x01010101u);
        v.y = __vadd4(v.y, unsigned(bias[row + 1]) * 0x01010101u);
    }
    if (!b.kind) {
        reinterpret_cast<uint2*>(dest + b.first)[tile * 32 + octet] = v;
        return;
    }
    unsigned start = b.first, width = 256;
    if (b.kind < 3) {
        const unsigned col = tile / 80;
        tile = ((col / 4) * 80 + tile % 80) * 4 + (col & 3);
        if (tile >= 10880) { start = b.second; tile -= 10880; }
        octet = (octet / 4 * 2 + b.kind - 1) * 4 + (octet & 3);
        width = 512;
    }
    byte* out = dest + start + tile * (width / 4 * 3);
    reinterpret_cast<unsigned*>(out)[octet] = (v.x & 0x3f3f3f3fu) | ((v.y & 0x30303030u) << 2);
    reinterpret_cast<unsigned short*>(out + width / 2)[octet] =
        (v.y & 15) | ((v.y >> 4) & 0xf0) | ((v.y >> 8) & 0xf00) | ((v.y >> 12) & 0xf000);
}

