// Device correctness check for the Qwen3.8-27B FFN layout. Requires no checkpoint.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" __global__ void ffn_gu_alias(const uint4*, const uint4*, const uint2*, const uint2*, uint4*, unsigned);
extern "C" __global__ void cycle_down_scales(const unsigned char*, unsigned char*, unsigned, unsigned);
extern "C" __global__ void wh_encode_scales(const unsigned char*, unsigned char*, unsigned*, unsigned);
extern "C" __global__ void pair_down_bank(const uint4*, uint4*, unsigned, unsigned);

using Bytes = std::vector<unsigned char>;
constexpr unsigned tiles = 272 * 80;
constexpr size_t codes = 2048ull * tiles;
constexpr size_t raw = 256ull * tiles;
constexpr size_t packed = 192ull * tiles;
constexpr size_t guard = 256;
constexpr unsigned char marker = 0xa9;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static void equal(const Bytes& a, const Bytes& b, const char* label) {
    if (a != b) throw std::runtime_error(label);
}

struct Buffer {
    unsigned char* base{};
    size_t size;
    explicit Buffer(size_t n) : size(n) {
        check(cudaMalloc(&base, n + 2 * guard));
        check(cudaMemset(base, marker, n + 2 * guard));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(base); }
    unsigned char* ptr() const { return base + guard; }
    Bytes bytes(size_t n) const {
        if (n > size) throw std::runtime_error("read beyond allocation");
        Bytes output(n);
        check(cudaMemcpy(output.data(), ptr(), n, cudaMemcpyDeviceToHost));
        return output;
    }
    void upload(const Bytes& data) {
        if (data.size() != size) throw std::runtime_error("incorrect fixture size");
        check(cudaMemcpy(ptr(), data.data(), size, cudaMemcpyHostToDevice));
    }
    void verify_guard() const {
        Bytes value(guard), expected(guard, marker);
        for (const unsigned char* p : {base, ptr() + size}) {
            check(cudaMemcpy(value.data(), p, guard, cudaMemcpyDeviceToHost));
            equal(value, expected, "guard changed");
        }
    }
};

static Bytes pattern(size_t n, uint32_t seed, bool scale) {
    Bytes data(n);
    for (auto& x : data) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        x = scale ? 64u + (seed & 63u) : seed & 255u;
    }
    return data;
}

static void wait_kernel() {
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}

static void publish(const Buffer& scratch, size_t& offset, const Buffer& dst, size_t n) {
    if (offset + n > scratch.size || n > dst.size) throw std::runtime_error("invalid publish bounds");
    check(cudaMemcpy(dst.ptr(), scratch.ptr() + offset, n, cudaMemcpyDeviceToDevice));
    offset += n;
}

static void run() {
    Buffer ga(codes), up(codes), gs(raw), us(raw), scratch(2 * (codes + raw));
    auto gate_data = pattern(codes, 41, false), up_data = pattern(codes, 57, false);
    auto gate_scale = pattern(raw, 11, true), up_scale = pattern(raw, 89, true);
    ga.upload(gate_data); up.upload(up_data); gs.upload(gate_scale); us.upload(up_scale);

    // Keep the same bank addresses for forward and inverse publication.
    for (unsigned pass = 0; pass < 4; ++pass) {
        unsigned inverse = pass & 1;
        ffn_gu_alias<<<tiles, 256>>>((uint4*)ga.ptr(), (uint4*)up.ptr(), (uint2*)gs.ptr(),
                                     (uint2*)us.ptr(), (uint4*)scratch.ptr(), inverse);
        wait_kernel();
        size_t pos = 0;
        publish(scratch, pos, ga, codes); publish(scratch, pos, up, codes);
        publish(scratch, pos, gs, inverse ? raw : packed);
        publish(scratch, pos, us, inverse ? raw : packed);
        if (inverse) {
            equal(ga.bytes(codes), gate_data, "GATE code round trip");
            equal(up.bytes(codes), up_data, "UP code round trip");
            equal(gs.bytes(raw), gate_scale, "GATE scale round trip");
            equal(us.bytes(raw), up_scale, "UP scale round trip");
        } else {
            const auto g = gs.bytes(raw), u = us.bytes(raw);
            if (!std::equal(g.begin() + packed, g.end(), gate_scale.begin() + packed) ||
                !std::equal(u.begin() + packed, u.end(), up_scale.begin() + packed))
                throw std::runtime_error("publication overwrote a canonical tail");
        }
    }
    Buffer down(raw), reference(packed), flag(sizeof(unsigned));
    auto down_scale = pattern(raw, 71, true);
    down.upload(down_scale);
    constexpr unsigned workers = (tiles * 32 + 255) / 256;
    for (unsigned pass = 0; pass < 2; ++pass) {
        check(cudaMemset(flag.ptr(), 0, sizeof(unsigned)));
        wh_encode_scales<<<workers, 256>>>(down.ptr(), reference.ptr(), (unsigned*)flag.ptr(), tiles);
        cycle_down_scales<<<workers, 256>>>(down.ptr(), scratch.ptr(), tiles, 0);
        wait_kernel();
        equal(flag.bytes(sizeof(unsigned)), Bytes(sizeof(unsigned)), "valid bank rejected");
        equal(scratch.bytes(packed), reference.bytes(packed), "DOWN packed layout");
        size_t pos = 0; publish(scratch, pos, down, packed);
        cycle_down_scales<<<workers, 256>>>(down.ptr(), scratch.ptr(), tiles, 1);
        wait_kernel();
        pos = 0; publish(scratch, pos, down, raw);
        equal(down.bytes(raw), down_scale, "DOWN scale round trip");
    }
    for (unsigned inverse : {0u, 1u}) {
        const unsigned count = static_cast<unsigned>(codes / sizeof(uint4));
        pair_down_bank<<<(count + 255) / 256, 256>>>((uint4*)ga.ptr(), (uint4*)ga.ptr(), count, inverse);
        wait_kernel();
    }
    equal(ga.bytes(codes), gate_data, "DOWN weight nibble round trip");
    for (unsigned char invalid : {0u, 63u, 128u, 255u}) {
        check(cudaMemcpy(down.ptr() + raw - 1, &invalid, 1, cudaMemcpyHostToDevice));
        check(cudaMemset(flag.ptr(), 0, sizeof(unsigned)));
        wh_encode_scales<<<workers, 256>>>(down.ptr(), reference.ptr(), (unsigned*)flag.ptr(), tiles);
        wait_kernel();
        unsigned rejected = 0;
        check(cudaMemcpy(&rejected, flag.ptr(), sizeof(rejected), cudaMemcpyDeviceToHost));
        if (rejected != 1) throw std::runtime_error("out-of-range scale admitted");
    }
    for (const Buffer* b : {&ga, &up, &gs, &us, &scratch, &down, &reference, &flag}) b->verify_guard();
}

int main() {
    try {
        run();
        std::puts("PASS: full-size GATE/UP and DOWN banks, two reversible cycles, independent DOWN pack, four invalid inputs, all redzones.");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

