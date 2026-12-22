// Direct dispatch is independent of BVHBase::ParallelFor's suppression rules.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace tinybvh;

template<class T> static void emit(T value) {
    if (std::fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
}

struct Record {
    uint32_t launches = 0, waits = 0;
    static void spawn(void (*job)(void*), const void* payload, uint32_t, void* data) {
        ++static_cast<Record*>(data)->launches;
        job(const_cast<void*>(payload));
    }
    static void barrier(void* data) { ++static_cast<Record*>(data)->waits; }
    static void reverse(uint32_t n, void (*body)(uint32_t, void*), void* payload, void*) {
        emit(n);
        while (n) {
            emit(--n);
            body(n, payload);
        }
    }
};

static void dispatch(const BVHContext& ctx, const Record& log, bool builtin) {
    std::atomic<uint32_t> value{0};
    auto ptr = &value;
    for (int i = 0; i < 3; ++i)
        tinybvh_spawn(ctx, [](void* p) {
            std::atomic<uint32_t>* counter;
            std::memcpy(&counter, p, sizeof(counter));
            counter->fetch_add(1);
        }, &ptr, sizeof(ptr));
    tinybvh_barrier(ctx);
    tinybvh_barrier(ctx);
    emit(log.launches);
    emit(log.waits);
    emit(value.load());
    for (uint32_t n : {0, 1, 7}) {
        tinybvh_parallel_for(ctx, n, [&](uint32_t i) {
            // Default worker order is unspecified. Fallback and reverse are serial.
            if (!builtin) emit(i);
            value.fetch_add(1u << i);
        });
        emit(value.load());
    }
}

template<class F, class I, class V> static void metric(const BVHContext& ctx) {
    for (I n : {1, 13, 301}) {
        std::vector<V> vertices(3*n);
        for (I i = 0; i < n; ++i) {
            for (I k = 0; k < 3; ++k) {
                V& v = vertices[3*i+k];
                v.x = F(i % 19) + F(k == 1) * F(1.25);
                v.y = F(i / 19) + F(k == 2) * F(1.5);
                v.z = F(i % 3) / 8 + F(k == 1) / 4;
            }
        }
        impl::BVH<F,I> bvh;
        bvh.BuildQuick(vertices.data(), n);
        bvh.context = ctx;
        emit(bvh.usedNodes);
        for (bool enabled : {false, true}) {
            bvh.settings.enableThreading = enabled;
            emit(bvh.EPOCost());
            if (n > 1) emit(bvh.EPOCost(bvh.bvhNode[0].leftFirst));
        }
    }
}

// Build a line of separated triangles to hit the exact conversion threshold.
// Fitting the large case leaves holes that Compact must skip.
template<class F, class I, class V> static void compact(const BVHContext& ctx) {
    for (I n : {1, 4095, 4096, 7103}) {
        std::vector<V> vertices(3*n);
        for (I i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) {
            V& v = vertices[3*i+k];
            v.x = F(i*2 + (k == 1));
            v.y = F(k == 2);
            v.z = F(0);
        }
        impl::BVH<F,I> bvh;
        bvh.settings.enableThreading = false;
        bvh.BuildQuick(vertices.data(), n);
        if (n == 7103) bvh.FitLeafs(5);
        bvh.context = ctx;
        emit(bvh.usedNodes);
        for (bool enabled : {true, false}) {
            bvh.settings.enableThreading = enabled;
            bvh.Compact();
            emit(bvh.usedNodes);
            for (I i = 0; i < bvh.usedNodes; ++i) if (i != 1) {
                const auto& node = bvh.bvhNode[i];
                for (int k = 0; k < 3; ++k) emit(node.aabbMin[k]);
                for (int k = 0; k < 3; ++k) emit(node.aabbMax[k]);
                emit(node.leftFirst);
                emit(node.triCount);
            }
            for (I i = 0; i < n; ++i) emit(bvh.primIdx[i]);
        }
    }
}

int main() {
    // All eight combinations of custom and null hooks, then the built-in pool.
    for (unsigned mask = 0; mask <= 8; ++mask) {
        BVHContext ctx;
        Record log;
        if (mask != 8) {
            ctx.userdata = &log;
            ctx.spawn = mask & 1 ? Record::spawn : nullptr;
            ctx.barrier = mask & 2 ? Record::barrier : nullptr;
            ctx.parallel_for = mask & 4 ? Record::reverse : nullptr;
        }
        dispatch(ctx, log, mask == 8);
        metric<float, uint32_t, bvhvec4>(ctx);
        metric<double, uint64_t, bvhdbl3>(ctx);
        if (mask == 0 || mask == 4 || mask == 8) {
            compact<float, uint32_t, bvhvec4>(ctx);
            compact<double, uint64_t, bvhdbl3>(ctx);
        }
    }
    tinybvh_shutdown_builtin_pool();
}
