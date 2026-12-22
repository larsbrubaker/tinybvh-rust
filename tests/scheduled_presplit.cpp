// Each triangle spans the x=2 split plane. The generated fragments, not
// the source triangles, reach the default threaded builder threshold.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>

template<class T> static void emit(T value) {
    if (std::fwrite(&value, sizeof value, 1, stdout) != 1) std::abort();
}
static void spawn(void (*fn)(void*), const void* data, uint32_t, void*) {
    emit(101u);
    fn(const_cast<void*>(data));
}
static void barrier(void*) { emit(102u); }
static void reverse(uint32_t n, void (*fn)(uint32_t,void*), void* data, void*) {
    emit(n);
    while (n) {
        emit(--n);
        fn(n, data);
    }
}

template<class F, class I, class V> static void cases() {
    const I n = 25000;
    std::vector<V> vertices(3*n);
    for (I i = 0; i < n; ++i) for (I k = 0; k < 3; ++k) {
        V& v = vertices[3*i+k];
        v.x = F((i % 2) + 3 * (k == 1));
        v.y = F(k == 2);
        v.z = F((i * 37) % 5000) * 4;
    }
    for (bool sweep : {false,true}) for (bool post : {false,true}) {
        tinybvh::impl::BVH<F,I> b;
        b.context.spawn = spawn;
        b.context.barrier = barrier;
        b.context.parallel_for = reverse;
        b.settings.enableThreading = true;
        b.settings.useSIMDifavailable = false;
        b.settings.useFullSweep = sweep;
        b.settings.usePresplitting = true;
        b.settings.presplitFactor = 1.25f;
        b.settings.presplitPostPass = post;
        b.c_trav = 32.f;
        b.c_int = 1.f;
        b.Build(vertices.data(), n);
        emit(103u);
        emit(b.triCount);
        emit(b.idxCount);
        emit(b.allocatedNodes);
        emit(b.usedNodes);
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
    cases<float, uint32_t, tinybvh::bvhvec4>();
    cases<double, uint64_t, tinybvh::bvhdbl3>();
}
