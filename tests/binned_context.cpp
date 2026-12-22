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

// Drain in FIFO order. Jobs may enqueue descendants inside the barrier.
struct Scheduler {
    struct Task {
        void (*job)(void*);
        alignas(16) unsigned char data[64];
    };
    std::deque<Task> tasks;
    bool deferred;
    static void spawn(void (*job)(void*), const void* src, uint32_t size, void* data) {
        emit(uint8_t(1));
        auto& s = *static_cast<Scheduler*>(data);
        Task task{job, {}};
        if (size > sizeof(task.data)) std::abort();
        std::memcpy(task.data, src, size);
        if (s.deferred) s.tasks.push_back(task);
        else task.job(task.data);
    }
    static void wait(void* data) {
        emit(uint8_t(2));
        auto& s = *static_cast<Scheduler*>(data);
        while (!s.tasks.empty()) {
            auto task = s.tasks.front();
            s.tasks.pop_front();
            task.job(task.data);
        }
    }
};

template<class F, class I> static void run() {
    using B = impl::BVH<F,I>;
    const I n = BVHBINS == 8 ? 50000 : 50011;
    std::vector<typename B::Vertex> vertices(3*n);
    for (I i = 0; i < n; ++i) {
        // Repeated triangles force midpoint fallback inside terminal bins.
        const I j = (i * 7919) % 10000;
        for (I k = 0; k < 3; ++k) {
            auto& p = vertices[3*i+k];
            p.x = F(j % 125) * 2 + F(k == 1);
            p.y = F(j / 125) * 2 + F(k == 2);
            p.z = F(j % 7) / 8;
        }
    }
    for (int mode : {0, 1, 2}) {
        Scheduler scheduler;
        scheduler.deferred = mode == 1;
        B b;
        b.context.userdata = &scheduler;
        b.context.spawn = Scheduler::spawn;
        b.context.barrier = Scheduler::wait;
        b.context.parallel_for = nullptr;
        b.settings.enableThreading = mode != 2;
        b.settings.useSIMDifavailable = false;
        b.settings.keepSplitting = mode == 1;
        b.c_trav = 1.25f;
        b.c_int = 1.75f;
        b.Build(vertices.data(), n);
        if (!scheduler.tasks.empty()) std::abort();
        emit(uint8_t(0));
        emit(b.usedNodes);
        for (I i = 0; i < b.usedNodes; ++i) if (i != 1) {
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
    run<float, uint32_t>();
    run<double, uint64_t>();
}
