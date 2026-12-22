#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;
#include "support/dynamic_snapshot.h"

static std::vector<uint32_t> trace;
static void reverse(uint32_t n, void (*fn)(uint32_t,void*), void* payload, void*) {
    trace.push_back(n);
    while (n) fn(--n, payload);
}

template<int M, class F, class I, class V> void compare() {
    using Cpu = std::conditional_t<M == 4, impl::BVH4_CPU<F,I>, impl::BVH8_CPU<F,I>>;
    constexpr I n = 32768;
    std::vector<V> v(3*n);
    uint32_t seed = 47;
    auto rnd = [&]() { seed = 1664525 * seed + 1013904223; return F(seed >> 16) / 65536; };
    for (I i = 0; i < n; i++) {
        const F x = rnd(), y = rnd(), z = rnd();
        for (I k = 3*i; k < 3*i+3; k++) {
            v[k].x = x + rnd()/4; v[k].y = y + rnd()/4; v[k].z = z + rnd()/4;
        }
    }
    BVHContext ctx;
    ctx.malloc = [](size_t bytes, void*) { return memset(malloc64(bytes), 0, bytes); };
    ctx.spawn = nullptr;
    ctx.barrier = nullptr;
    ctx.parallel_for = reverse;
    Cpu cpu(ctx);
    cpu.settings.useSIMDifavailable = false;
    cpu.settings.enableThreading = true;
    cpu.Build(v.data(), n);
    auto dump = [&]() {
        for (uint32_t count : trace) emit(count);
        emit(0u);
        trace.clear();
        snapshot<M,F>(cpu);
    };
    trace.clear();
    for (auto& p : v) p.z -= p.y / 4;
    cpu.Refit();
    dump();
    cpu.Optimize(2, 3);
    dump();
}
int main() {
    compare<4,float,uint32_t,bvhvec4>();
    compare<8,float,uint32_t,bvhvec4>();
    compare<4,double,uint64_t,bvhdbl3>();
    compare<8,double,uint64_t,bvhdbl3>();
}
