#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T v) {
    if (fwrite(&v, sizeof(v), 1, stdout) != 1) std::abort();
}

// A reused f32 leaf has 32 bytes past its last ID which may contain data
// from an older node. Normalize only that padding on a copy before output.
template<int M, class F, class Cpu> void snapshot(Cpu& cpu) {
    emit(cpu.SAHCost(0));
    emit(cpu.usedBlocks);
    std::vector<unsigned char> bytes(size_t(cpu.usedBlocks) * 64);
    if constexpr (M == 4) memcpy(bytes.data(), cpu.bvh4Data, bytes.size());
    else memcpy(bytes.data(), cpu.bvh8Data, bytes.size());
    if constexpr (sizeof(F) == 4) {
        std::vector<uint32_t> work{0};
        while (!work.empty()) {
            const size_t offset = size_t(work.back()) * 64;
            work.pop_back();
            typename Cpu::BVHNode node;
            memcpy(&node, bytes.data() + offset, sizeof(node));
            for (uint32_t addr : node.child) {
                if (addr & 0x80000000u) continue;
                if (addr & 0x40000000u)
                    memset(bytes.data() + size_t(addr & 0x1fffffffu) * 64 + 160, 0, 32);
                else work.push_back(addr);
            }
        }
    }
    if (fwrite(bytes.data(), 1, bytes.size(), stdout) != bytes.size()) std::abort();
    using Vec = typename Cpu::Vec3;
    for (int i = 0; i < 256; i++) {
        typename Cpu::Ray r(Vec(F(i % 16) / 16, F(i / 16) / 16, 2), Vec(F(-0.), 0, -1), i % 3 ? F(4) : F(1));
        emit(uint8_t(cpu.IsOccluded(r)));
        emit(cpu.Intersect(r));
        emit(r.hit.t);
        if (r.hit.t < 4) { emit(r.hit.u); emit(r.hit.v); emit(r.hit.prim); }
    }
}

template<int M, class F, class I, class V> void compare() {
    using Cpu = std::conditional_t<M == 4, impl::BVH4_CPU<F,I>, impl::BVH8_CPU<F,I>>;
    for (I n : {1, 37, 4097, 257, 69630}) {
        BVHContext ctx;
        ctx.malloc = [](size_t bytes, void*) { return memset(malloc64(bytes), 0, bytes); };
        Cpu cpu(ctx);
        cpu.settings.enableThreading = false;
#if defined(BVH_USENEON) || defined(BVH_USEAVX2)
        cpu.settings.useSIMDifavailable = n == 69630;
#else
        cpu.settings.useSIMDifavailable = false;
#endif
        if (n != 1 && n != 69630) { cpu.c_trav = 1.75f; cpu.c_int = .625f; }
        std::vector<V> v(3*n);
        uint32_t seed = 47;
        auto rnd = [&]() { seed = 1664525 * seed + 1013904223; return F(seed >> 16) / 65536; };
        for (I i = 0; i < n; i++) {
            const F x = rnd(), y = rnd(), z = rnd();
            for (I k = 3*i; k < 3*i+3; k++) {
                v[k].x = x + rnd()/4; v[k].y = y + rnd()/4; v[k].z = z + rnd()/4;
            }
        }
        if (n == 69630) {
            FILE* f = fopen("cpp-reference/testdata/bunny.bin","rb");
            uint32_t count;
            if (!f || fread(&count,4,1,f) != 1 || count != n) std::abort();
            for (V& p : v) {
                float src[4];
                if (fread(src,4,4,f) != 4) std::abort();
                p.x = F(src[0]); p.y = F(src[1]); p.z = F(src[2]);
            }
            fclose(f);
        }
        const auto initial = v;
        std::vector<I> idx(3*n);
        for (I j = 0; j < 3*n; j++) idx[j] = 3*n-1-j;
        struct Record { V point; F extra[4]; };
        std::vector<Record> records(3*n);
        auto sync = [&]() { for (I j = 0; j < 3*n; j++) records[j].point = v[j]; };
        if (n == 4097) {
            sync();
            typename Cpu::Slice slice(&records[0].point, 3*n, sizeof(Record));
            cpu.Build(slice, idx.data(), n);
        } else if (n == 37) cpu.Build(v.data(), idx.data(), n);
        else if (n == 257) cpu.BuildHQ(v.data(), n);
        else cpu.Build(v.data(), n);
        auto dump = [&]() { snapshot<M,F>(cpu); };
        dump();
        if (n == 257) { cpu.Optimize(3, 8); dump(); continue; }
        for (I j = 0; j < 3*n; j++) {
            v[j].x += F(int(j % 13) - 6) / 256;
            v[j].z -= v[j].y / 4;
        }
        sync();
        cpu.Refit(); dump();
        if (n > 1) { cpu.Optimize(3, 8); dump(); }
        std::copy(initial.begin(), initial.end(), v.begin());
        sync();
        cpu.Refit(); dump();
    }
}

int main() {
    compare<4,double,uint64_t,bvhdbl3>();
    compare<8,double,uint64_t,bvhdbl3>();
    compare<4,float,uint32_t,bvhvec4>();
    compare<8,float,uint32_t,bvhvec4>();
}
