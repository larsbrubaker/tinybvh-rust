#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

template<class T> static void emit(T value) {
    if (std::fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
}
static void reverse(uint32_t n, void (*body)(uint32_t, void*), void* payload, void*) {
    emit(n);
    while (n) {
        emit(--n);
        body(n, payload);
    }
}

template<class F, class I, class V> static void cases() {
    for (I groups : {4095, 4096, 6145, 67585}) {
        // Only one oversized leaf. Other slices still run the split pass.
        const I n = groups + 13;
        std::vector<V> vertices(3*n), boxes(2*n);
        for (I i = 0; i < n; ++i) {
            const F x = F(i < groups ? i : 0) * 4;
            for (I k = 0; k < 3; ++k) {
                V& v = vertices[3*i+k];
                v.x = x + F(k == 1);
                v.y = F(k == 2);
                v.z = F(0);
            }
            for (I k = 0; k < 2; ++k) {
                V& b = boxes[2*i+k];
                b.x = x + F(k);
                b.y = F(k);
                b.z = F(0);
            }
        }
        for (unsigned mode : {0, 1, 2, 3}) {
            if (groups != 6145 && mode != 0) continue;
            impl::BVH<F,I> b;
            b.settings.enableThreading = false;
            if (mode == 3) b.BuildAABB(boxes.data(), n);
            else b.BuildQuick(vertices.data(), n);
            b.context.spawn = nullptr;
            b.context.barrier = nullptr;
            b.context.parallel_for = mode == 1 ? nullptr : reverse;
            b.settings.enableThreading = mode != 2;
            for (I limit : {3, 7}) {
                b.FitLeafs(limit);
                emit(b.usedNodes);
                for (I j = 0; j < b.usedNodes; ++j) if (j != 1) {
                    auto& node = b.bvhNode[j];
                    for (int a = 0; a < 3; ++a) emit(node.aabbMin[a]);
                    for (int a = 0; a < 3; ++a) emit(node.aabbMax[a]);
                    emit(node.leftFirst);
                    emit(node.triCount);
                }
                for (I i = 0; i < n; ++i) emit(b.primIdx[i]);
            }
        }
    }
}
int main() {
    cases<float, uint32_t, bvhvec4>();
    cases<double, uint64_t, bvhdbl3>();
}
