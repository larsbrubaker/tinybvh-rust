#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T value) {
    if (fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
}

template<int M, class F, class I, class V> void compare() {
    using Cpu = std::conditional_t<M == 4, impl::BVH4_CPU<F,I>, impl::BVH8_CPU<F,I>>;
    for (I n : {1, 257, 513}) {
        std::vector<V> v(3*n);
        uint32_t seed = 47;
        auto rnd = [&]() { seed = 1664525 * seed + 1013904223; return F(seed >> 16) / 65521; };
        for (I i = 0; i < n; i++) {
            const F x = rnd(), y = rnd(), z = rnd();
            for (I j = 3*i; j < 3*i+3; j++) {
                v[j].x = x + rnd()/4;
                v[j].y = y + rnd()/4;
                v[j].z = z + rnd()/4;
                emit(v[j].x); emit(v[j].y); emit(v[j].z);
            }
        }
        Cpu cpu;
        cpu.settings.enableThreading = false;
        auto dump = [&]() {
            I count;
            if constexpr (M == 4) count = cpu.bvh4.usedNodes;
            else count = cpu.bvh8.usedNodes;
            emit(uint32_t(count));
            for (I i = 0; i < count; i++) emit(cpu.SAHCost(i));
        };
        if (n == 257) {
            cpu.BuildHQ(v.data(), n);
            dump();
            continue;
        }
        cpu.c_trav = 1.75f;
        cpu.c_int = .625f;
        cpu.Build(v.data(), n);
        dump();
        for (auto& p : v) p.z -= p.y / 4;
        cpu.Refit();
        dump();
        if (n > 1) {
            cpu.Optimize(3, 8);
            dump();
        }
    }
}

int main() {
    compare<4,double,uint64_t,bvhdbl3>();
    compare<8,double,uint64_t,bvhdbl3>();
    compare<4,float,uint32_t,bvhvec4>();
    compare<8,float,uint32_t,bvhvec4>();
}
