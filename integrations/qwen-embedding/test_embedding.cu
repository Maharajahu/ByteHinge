// Standalone GPU test for the BLACKFURY Exact v1.0.6 adaptive embedding codec.
#include "bf105_embedding.cu"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

// The kernel sees an aligned payload between two 256-byte sentinels.
template<typename T> class Buffer {
    uint8_t* base = nullptr;
    size_t bytes;
public:
    explicit Buffer(size_t count) : bytes(count * sizeof(T)) {
        checked(cudaMalloc(&base, bytes + 512));
        checked(cudaMemset(base, 0xd3, bytes + 512));
    }
    ~Buffer() { cudaFree(base); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* data() { return reinterpret_cast<T*>(base + 256); }
    void write(const T* source) { checked(cudaMemcpy(data(), source, bytes, cudaMemcpyHostToDevice)); }
    void read(T* dest) { checked(cudaMemcpy(dest, data(), bytes, cudaMemcpyDeviceToHost)); }
    void check_guards() {
        for (auto offset : {size_t(0), 256 + bytes}) {
            std::array<uint8_t, 256> guard{};
            checked(cudaMemcpy(guard.data(), base + offset, guard.size(), cudaMemcpyDeviceToHost));
            require(std::all_of(guard.begin(), guard.end(), [](uint8_t x){ return x == 0xd3; }), "guard overwritten");
        }
    }
};

struct Fixture {
    std::vector<uint16_t> raw;
    std::vector<Descriptor> directory;
    size_t heap_bytes = 0;
    std::array<unsigned, 3> kinds{};
};

static Fixture fixture() {
    constexpr unsigned rows = 18;
    Fixture f;
    f.raw.resize(rows * width);
    for (unsigned row = 0; row < rows; ++row) {
        uint16_t* words = &f.raw[row * width];
        for (unsigned col = 0; col < width; ++col) {
            // The first 13 rows contain every possible BF16 bit pattern.
            const auto exp = row < 16 ? 115u + col % 8 : 108u + col % 16;
            words[col] = row < 13 ? uint16_t(row * width + col)
                                  : uint16_t(((col & 1u) << 15) | (exp << 7) | ((col + row) & 127u));
        }
        if (row == 14 || row == 17) {
            const uint16_t unusual[]{0x0000,0x8000,0x0001,0x807f,0x0080,0x7f80,0xff80,0xffff,0x7f81,0x7f7f};
            const unsigned columns[]{0,1023,1024,2047,2048,3071,3072,4095,4096,width-1};
            for (unsigned i = 0; i < 10; ++i) words[columns[i]] = unusual[i];
        }
        unsigned tag = 0, patches = 0, stored = width * 2;
        for (const unsigned bits : {3u, 4u}) {
            const unsigned base = bits == 3 ? 115 : 108;
            unsigned outside = 0;
            for (unsigned col = 0; col < width; ++col) {
                const unsigned exp = (words[col] >> 7) & 255u;
                outside += exp < base || exp >= base + (1u << bits);
            }
            const unsigned bytes = (width + groups * bits + 4 * outside + 15) & ~15u;
            if (bytes < stored) { stored = bytes; patches = outside; tag = bits - 2; }
        }
        f.directory.push_back({uint32_t(f.heap_bytes / 16), (tag << tag_shift) | patches});
        ++f.kinds[tag];
        f.heap_bytes += stored;
    }
    require(f.kinds[0] && f.kinds[1] && f.kinds[2], "fixture missing a storage class");
    return f;
}

static void run() {
    const Fixture f = fixture();
    const unsigned rows = unsigned(f.directory.size());
    const unsigned vectors = rows * groups;
    Buffer<uint16_t> raw(f.raw.size()), restored(f.raw.size());
    Buffer<Descriptor> directory(rows);
    Buffer<uint8_t> heap(f.heap_bytes);
    Buffer<unsigned> error(1);
    raw.write(f.raw.data());
    directory.write(f.directory.data());
    unsigned failures = 0;
    error.write(&failures);
    auto compare = [&] {
        bh_embed_equal<<<(vectors+255)/256,256>>>(reinterpret_cast<uint4*>(raw.data()),
                         reinterpret_cast<uint4*>(restored.data()),vectors,error.data());
        checked(cudaGetLastError());
        error.read(&failures);
    };
    for (unsigned rep = 0; rep < 5; ++rep) {
        for (unsigned first = 0; first < rows; first += 7) {
            const unsigned count = std::min(7u, rows-first);
            bh_embed_pack<<<count,256>>>(reinterpret_cast<Words*>(raw.data() + first*width),
                                         heap.data(),directory.data(),first,error.data());
            checked(cudaGetLastError());
            bh_embed_restore<<<dim3(count,5),128>>>(heap.data(),directory.data(),first,
                                                    reinterpret_cast<Words*>(restored.data() + first*width));
            checked(cudaGetLastError());
        }
        compare();
        require(failures == 0, "round trip mismatch");
        std::vector<uint16_t> back(f.raw.size());
        restored.read(back.data());
        require(back == f.raw, "CPU oracle mismatch");
        for (const unsigned count : {1u, 16u, 17u, 127u}) {
            std::vector<int> ids(count);
            for (unsigned i = 0; i < count; ++i) ids[i] = int((17 + i*7 + rep) % rows);
            if (count > 2) { ids[1] = ids[0]; ids.back() = 0; }
            Buffer<int> index(count);
            index.write(ids.data());
            Buffer<uint16_t> out(count * width);
            Words* dst = reinterpret_cast<Words*>(out.data());
            if (count <= 16) bh_embed_lookup_short<<<dim3(count,5),128>>>(heap.data(),directory.data(),index.data(),dst);
            else bh_embed_lookup<<<count,256>>>(heap.data(),directory.data(),index.data(),dst);
            checked(cudaGetLastError());
            std::vector<uint16_t> got(count * width);
            out.read(got.data());
            for (unsigned i = 0; i < count; ++i) {
                require(std::memcmp(got.data()+i*width, f.raw.data()+ids[i]*width, width*2) == 0,
                        "gather returned incorrect bits");
            }
            std::vector<int> got_ids(count);
            index.read(got_ids.data());
            require(got_ids == ids, "gather altered IDs");
            index.check_guards(); out.check_guards();
        }
    }
    std::vector<uint16_t> input(f.raw.size());
    raw.read(input.data());
    require(input == f.raw, "pack altered input");
    std::vector<Descriptor> descriptors(rows);
    directory.read(descriptors.data());
    require(std::memcmp(descriptors.data(), f.directory.data(), rows*sizeof(Descriptor)) == 0, "directory altered");
    uint16_t changed = f.raw[0] ^ 1u;
    checked(cudaMemcpy(restored.data(), &changed, sizeof(changed), cudaMemcpyHostToDevice));
    compare();
    require(failures == 1, "one-bit negative control missed");
    // Overstate one row's exception count. Pack must flag it, without reading nonexistent entries.
    const unsigned row = rows-1;
    ++descriptors[row].info;
    directory.write(descriptors.data());
    bh_embed_pack<<<1,256>>>(reinterpret_cast<Words*>(raw.data()+row*width),heap.data(),directory.data(),row,error.data());
    checked(cudaGetLastError());
    error.read(&failures);
    require(failures == 2, "incorrect exception count missed");
    raw.check_guards(); restored.check_guards(); heap.check_guards(); directory.check_guards(); error.check_guards();
    std::printf("PASS: %u rows (%u raw, %u exp3, %u exp4), all 65536 BF16 bit patterns, "
                "five round trips, 1/16/17/127-row gathers, two negative controls, all guards intact.\n",
                rows,f.kinds[0],f.kinds[1],f.kinds[2]);
}

int main() {
    try { run(); return 0; }
    catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
