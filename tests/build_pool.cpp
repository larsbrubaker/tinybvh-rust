// Exercise the pinned default task hooks directly and through both full sweeps.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <atomic>
#include <cstdio>
#include <vector>
using namespace tinybvh;

using Counter = std::atomic<uint32_t>;
struct Job { Counter* counts; uint32_t id; };

static void visit(void* data) {
    auto job = *static_cast<Job*>(data);
    job.counts[job.id].fetch_add(1);
    if (job.id < 63) {
        for (uint32_t k = 1; k <= 2; ++k) {
            Job child{job.counts, 2 * job.id + k};
            tinybvh_builtin_spawn(visit, &child, sizeof(child), nullptr);
        }
    }
}

static void mark(uint32_t i, void* data) {
    static_cast<Counter*>(data)[i].fetch_add(i + 1);
}

template<class T> static void emit(T value) {
    if (fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
}

static void work() {
    Counter counts[257];
    for (auto& x : counts) x.store(0);
    Job root{counts, 0};
    tinybvh_builtin_spawn(visit, &root, sizeof(root), nullptr);
    tinybvh_builtin_barrier(nullptr);
    for (auto& x : counts) emit(x.load());
    tinybvh_builtin_barrier(nullptr);
    for (uint32_t n : {0, 1, 3, 257}) {
        tinybvh_builtin_parallel_for(n, mark, counts, nullptr);
        for (auto& x : counts) emit(x.load());
    }
}

// Threaded allocation races for pairs of internal node IDs. Preserve child
// order, leaf offsets, primitive permutation and every bound in preorder.
template<class F, class I, class V> static void sweep(bool threaded) {
    constexpr I n = 50003;
    static_assert(n >= MT_BUILD_THRESHOLD);
    std::vector<V> verts(n * 3);
    for (I i = 0; i < n; ++i) {
        I j = (i * 7919) % n;
        for (I k = 0; k < 3; ++k) {
            auto& v = verts[3*i+k];
            v.x = F(j % 257) + F(k == 1) / 2;
            v.y = F(j / 257) + F(k == 2) / 2;
            v.z = F(j % 13) / 16;
        }
    }
    impl::BVH<F,I> tree;
    tree.settings.enableThreading = threaded;
    tree.settings.useFullSweep = true;
    tree.settings.useSIMDifavailable = false;
    tree.Build(verts.data(), n);
    emit(tree.usedNodes);
    for (I i = 0; i < n; ++i) emit(tree.primIdx[i]);
    auto dump = [&](auto& self, I i) -> void {
        const auto& node = tree.bvhNode[i];
        for (int k = 0; k < 3; ++k) emit(node.aabbMin[k]);
        for (int k = 0; k < 3; ++k) emit(node.aabbMax[k]);
        emit(node.triCount);
        if (node.triCount) emit(node.leftFirst);
        else {
            self(self, node.leftFirst);
            self(self, node.leftFirst + 1);
        }
    };
    dump(dump, 0);
}

int main() {
    tinybvh_shutdown_builtin_pool();
    for (bool threaded : {false, true}) {
        work();
        sweep<float, uint32_t, bvhvec4>(threaded);
        sweep<double, uint64_t, bvhdbl3>(threaded);
        tinybvh_shutdown_builtin_pool();
        tinybvh_shutdown_builtin_pool();
    }
}
