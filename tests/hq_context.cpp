#define MAXHQBINS 257
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstring>
#include <deque>
#include <vector>
using namespace tinybvh;

template<class T> static void emit(T value) {
    if (std::fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
}

struct Scheduler {
    struct Task {
        void (*job)(void*);
        alignas(16) unsigned char data[64];
    };
    std::deque<Task> pending;
    bool deferred;
    static void spawn(void (*job)(void*), const void* src, uint32_t size, void* data) {
        emit(int32_t(-1));
        auto& s = *static_cast<Scheduler*>(data);
        Task task{job, {}};
        if (size > sizeof(task.data)) std::abort();
        std::memcpy(task.data, src, size);
        if (s.deferred) s.pending.push_back(task);
        else task.job(task.data);
    }
    static void wait(void* data) {
        emit(int32_t(-2));
        auto& s = *static_cast<Scheduler*>(data);
        while (!s.pending.empty()) {
            auto task = s.pending.front();
            s.pending.pop_front();
            task.job(task.data);
        }
    }
    static void reverse(uint32_t n, void (*body)(uint32_t, void*), void* p, void*) {
        emit(int32_t(n));
        while (n) body(--n, p);
    }
};

enum Mode { Below, Inline, Fifo, Disabled, NoSpawn, NoBarrier, NoLoop, Wide };

template<class F, class I> static void run() {
    using B = impl::BVH<F,I>;
    std::vector<typename B::Vertex> vertices(3 * 50011);
    // Scattered long triangles force spatial splits across repeated grid cells.
    for (I i = 0; i < 50011; ++i) {
        const I j = (i * 7919) % 10000;
        for (I k = 0; k < 3; ++k) {
            auto& p = vertices[3*i+k];
            p.x = i % 193 == 0 ? F(250 * (k == 1)) : F(2 * (j % 125) + (k == 1));
            p.y = F(2 * (j / 125) + (k == 2));
            p.z = F(j % 7) / 8;
        }
    }
    for (auto mode : {Below, Inline, Fifo, Disabled, NoSpawn, NoBarrier, NoLoop, Wide}) {
        const I n = mode == Below ? 49999 : mode == Inline ? 50000 : 50011;
        Scheduler scheduler;
        scheduler.deferred = mode == Fifo || mode == NoLoop;
        B b;
        b.context.userdata = &scheduler;
        b.context.spawn = mode == NoSpawn ? nullptr : Scheduler::spawn;
        b.context.barrier = mode == NoBarrier ? nullptr : Scheduler::wait;
        b.context.parallel_for = mode == NoLoop ? nullptr : Scheduler::reverse;
        b.settings.enableThreading = mode != Disabled;
        b.settings.useSIMDifavailable = false;
        b.settings.useSpatialSplits = true;
        b.settings.keepSplitting = mode == Fifo;
        if (mode == Fifo) b.settings.minSpatialOverlap = -1.0f;
        b.hqbvhbins = mode == Wide ? 256 : 13;
        b.hqbvhoddeven = true;
        b.hqLeafPrims = 4;
        b.c_trav = 1.25f;
        b.c_int = 1.75f;
#ifdef TEST_HQ_INDEXED
        std::vector<I> ids(3*n);
        for (I i = 0; i < 3*n; ++i) ids[i] = 3*n-1-i;
        b.Build(vertices.data(), ids.data(), n);
#else
        b.Build(vertices.data(), n); // BuildHQ includes Compact.
#endif
        if (!scheduler.pending.empty()) std::abort();
        emit(int32_t(0));
        emit(b.usedNodes);
        emit(b.idxCount);
        emit(I(b.isRefittable()));
        emit(I(b.hasOrderedNodes()));
        emit(I(b.mayHaveHoles()));
        emit(I(b.isOverIndices()));
        emit(I(b.isOverAABBs()));
        emit(b.newNodePtr);
        emit(b.nextFrag);
        for (I i = 0; i < b.usedNodes; ++i) if (i != 1) {
            const auto& node = b.bvhNode[i];
            for (int k = 0; k < 3; ++k) emit(node.aabbMin[k]);
            for (int k = 0; k < 3; ++k) emit(node.aabbMax[k]);
            emit(node.leftFirst);
            emit(node.triCount);
        }
        for (I i = 0; i < b.idxCount; ++i) emit(b.primIdx[i]);
    }
}

int main() {
    run<float, uint32_t>();
    run<double, uint64_t>();
}
