#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#if !defined(BVH_USENEON) && !defined(BVH_USEAVX2)
#error "This test needs the native SIMD builder"
#endif
#include <cstdio>
#include <cstring>
#include <deque>
#include <vector>
using namespace tinybvh;

template <class T> static void emit(T value) {
    if (std::fwrite(&value, sizeof(value), 1, stdout) != 1)
        std::abort();
}

struct Scheduler {
    struct Task {
        void (*job)(void *);
        alignas(16) unsigned char data[64];
    };
    std::deque<Task> pending;
    bool deferred;
    static void spawn(void (*job)(void *), const void *src, uint32_t size, void *data) {
        emit(int32_t(-1));
        auto &s = *static_cast<Scheduler *>(data);
        Task task{job, {}};
        if (size > sizeof(task.data))
            std::abort();
        std::memcpy(task.data, src, size);
        if (s.deferred)
            s.pending.push_back(task);
        else
            task.job(task.data);
    }
    static void wait(void *data) {
        emit(int32_t(-2));
        auto &s = *static_cast<Scheduler *>(data);
        while (!s.pending.empty()) {
            auto task = s.pending.front();
            s.pending.pop_front();
            task.job(task.data);
        }
    }
    static void reverse(uint32_t n, void (*body)(uint32_t, void *), void *p, void *) {
        emit(int32_t(n));
        while (n)
            body(--n, p);
    }
};

enum Mode {
    Below,
    Inline,
    Fifo,
    Disabled,
    NoSpawn,
    NoBarrier,
    NoLoop,
    Single,
    Presplit,
    Capped,
    Sweep,
    Hploc,
    Cheapest,
    ShortInline,
    ShortFifo,
    EqualPriority,
    HQInline,
    HQFifo,
    HQDisabled,
    HQFallback,
    HQNoLoop
};

int main() {
    using I = uint32_t;
    std::vector<bvhvec4> vertices(3 * 110013);
    // Duplicate positions test forced fallback splits. Shuffle inputs so AVX
    // slice-local scatter order is observable in the final permutation.
    for (I i = 0; i < 110013; ++i) {
        const I source = (i * 7919) % 10000;
        // Concentrate one third of the input in a small region to skew the grid.
        const I j = i % 3 ? source : 94 + source % 28 + 125 * (58 + source / 28 % 21);
        for (I k = 0; k < 3; ++k) {
            auto &p = vertices[3 * i + k];
            p.x = float(2 * (j % 125) + (k == 1) * (i % 200 == 0 ? 128 : 1));
            p.y = float(2 * (j / 125) + (k == 2));
            p.z = float(j % 7) / 8;
        }
    }
    for (auto mode :
         {Below,  Inline,     Fifo,     Disabled,    NoSpawn,   NoBarrier,     NoLoop,
          Single, Presplit,   Capped,   Sweep,       Hploc,     Cheapest,      HQInline,
          HQFifo, HQDisabled, HQNoLoop, ShortInline, ShortFifo, EqualPriority, HQFallback}) {
        const I n = mode == Below                             ? 49999
                    : (mode == Inline || mode == ShortInline) ? 50000
                    : (mode == Fifo || mode == ShortFifo || mode == HQInline || mode == HQFifo)
                        ? 110013
                        : 50011;
        if (mode == ShortInline)
            for (I i = 0; i < 110013; i += 200)
                vertices[3 * i + 1].x = vertices[3 * i].x + 1;
        if (mode == HQFallback)
            for (I i = 3; i < 3 * n; i++)
                vertices[i] = vertices[i % 3];
        Scheduler scheduler;
        scheduler.deferred = mode == Fifo || mode == ShortFifo || mode == NoLoop ||
                             mode == HQNoLoop || mode == HQFifo;
        BVH b;
        b.context.userdata = &scheduler;
        b.context.spawn = mode == NoSpawn ? nullptr : Scheduler::spawn;
        b.context.barrier = mode == NoBarrier ? nullptr : Scheduler::wait;
        b.context.parallel_for =
            (mode == NoLoop || mode == HQNoLoop) ? nullptr : Scheduler::reverse;
        b.settings.enableThreading = mode != Disabled && mode != HQDisabled;
        b.settings.useSpatialSplits = mode >= HQInline;
        b.settings.useSIMDifavailable = true;
        b.settings.binnedBVH = false;
        b.settings.bonsaiGridPrims = mode == Single ? n : mode == Capped ? 128 : n / 10;
        b.settings.bonsaiPruneFactor = (mode == Inline || mode == ShortInline) ? 0.f : 0.1f;
        b.settings.usePresplitting = mode == Presplit || mode == EqualPriority;
        if (mode == Sweep)
            b.settings.bonsaiTopTree = BONSAI_TOP_FULLSWEEP;
        if (mode == Hploc)
            b.settings.bonsaiTopTree = BONSAI_TOP_HPLOC;
        if (mode == Cheapest)
            b.settings.bonsaiTopTree = BONSAI_TOP_CHEAPEST;
        b.settings.presplitFactor = 0.03f;
        b.settings.presplitPostPass = false;
        b.settings.keepSplitting = mode == Fifo || mode == ShortFifo;
        b.c_trav = 1.25f;
        b.c_int = 1.75f;
        b.Build(vertices.data(), n);
        if (!scheduler.pending.empty())
            std::abort();
        emit(int32_t(0));
        emit(b.usedNodes);
        emit(b.idxCount);
        emit(I(b.isRefittable()));
        emit(I(b.hasOrderedNodes()));
        emit(I(b.mayHaveHoles()));
        emit(I(b.isOverIndices()));
        emit(I(b.isOverAABBs()));
        emit(I(b.threadedBuild));
        emit(b.newNodePtr);
        emit(b.nextFrag);
        for (I i = 0; i < b.usedNodes; ++i)
            if (i != 1) {
                const auto &node = b.bvhNode[i];
                for (int k = 0; k < 3; ++k)
                    emit(node.aabbMin[k]);
                for (int k = 0; k < 3; ++k)
                    emit(node.aabbMax[k]);
                emit(node.leftFirst);
                emit(node.triCount);
            }
        for (I i = 0; i < b.idxCount; ++i)
            emit(b.primIdx[i]);
    }
}
