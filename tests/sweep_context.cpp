// Deterministic inline and FIFO schedules make physical allocation order observable.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <deque>
#include <vector>

template<class T> static void emit(T value) {
    if (std::fwrite(&value, sizeof value, 1, stdout) != 1) std::abort();
}

template<class F, class I> struct Schedule {
    using Args = tinybvh::impl::BVHBuildSubtreeArgs<F,I>;
    struct Job { void (*fn)(void*); Args args; };
    std::deque<Job> queue;
    std::vector<uint32_t> events;
    bool deferred;
    static void spawn(void (*fn)(void*), const void* p, uint32_t size, void* u) {
        auto& s = *static_cast<Schedule*>(u);
        if (size != sizeof(Args)) std::abort();
        s.events.push_back(101);
        Job job{fn, *static_cast<const Args*>(p)};
        if (s.deferred) s.queue.push_back(job);
        else fn(&job.args);
    }
    static void barrier(void* u) {
        auto& s = *static_cast<Schedule*>(u);
        s.events.push_back(102);
        while (!s.queue.empty()) {
            Job job = s.queue.front();
            s.queue.pop_front();
            job.fn(&job.args);
        }
    }
    static void reverse(uint32_t n, void (*fn)(uint32_t,void*), void* p, void* u) {
        auto& s = *static_cast<Schedule*>(u);
        s.events.push_back(n);
        while (n) {
            s.events.push_back(--n);
            fn(n, p);
        }
    }
};

template<class F, class I, class V> static void cases() {
    using S = Schedule<F,I>;
    for (int mode = 0; mode < 12; ++mode) {
        // Sixteen equal groups exercise the strict 5,000-primitive spawn limit.
        const I groups = mode >= 9 ? 16 : 100;
        const I n = mode == 9 ? 80000 : mode == 10 ? 80016 : mode == 0 ? 49999 : 50000;
        std::vector<V> vertices(3*n);
        // Repeated keys and equal-size subtrees. Force coincident points in
        // mode 7. Mode 8 has no profitable split but still needs a barrier.
        for (I i = 0; i < n; ++i) for (I k = 0; k < 3; ++k) {
            V& v = vertices[3*i+k];
            v.x = mode == 7 ? F(0) : F((i * 37) % groups * 4 + (k == 1));
            // Separate the last quarter so the larger *left* child is queued.
            if (mode == 11 && v.x >= F(48)) v.x += F(1024);
            v.y = F(mode != 7 && k == 2);
            v.z = F(0);
        }
        S s{};
        s.deferred = mode == 6 || mode == 7 || mode == 11;
        tinybvh::impl::BVH<F,I> b;
        b.settings.enableThreading = mode != 1;
        b.settings.useFullSweep = true;
        b.settings.useSIMDifavailable = false;
        b.settings.keepSplitting = mode == 7;
        b.c_trav = mode == 8 ? 100000.f : 1.25f;
        b.c_int = 0.75f;
        b.context.userdata = &s;
        b.context.spawn = mode == 2 ? nullptr : S::spawn;
        b.context.barrier = mode == 3 ? nullptr : S::barrier;
        b.context.parallel_for = mode == 4 ? nullptr : S::reverse;
        b.Build(vertices.data(), n);
        if (!s.queue.empty()) std::abort();
        emit(uint32_t(s.events.size()));
        for (auto e : s.events) emit(e);
        emit(b.usedNodes);
        for (I i = 0; i < b.usedNodes; ++i) {
            const auto& node = b.bvhNode[i];
            for (int k = 0; k < 3; ++k) emit(node.aabbMin[k]);
            for (int k = 0; k < 3; ++k) emit(node.aabbMax[k]);
            emit(node.leftFirst);
            emit(node.triCount);
        }
        for (I i = 0; i < n; ++i) emit(b.primIdx[i]);
    }
}
int main() {
    cases<float, uint32_t, tinybvh::bvhvec4>();
    cases<double, uint64_t, tinybvh::bvhdbl3>();
}
