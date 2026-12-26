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

template<class F, class I, class V> static void cases(const char* cache) {
    for (I groups : {4095, 4096, 6145, 67585, 12289}) {
        // The dense case splits every leaf. Other cases have one oversized leaf.
        const bool dense = groups == 12289;
        const I n = dense ? groups * 8 : groups + 13;
        std::vector<V> vertices(3*n), boxes(2*n);
        for (I i = 0; i < n; ++i) {
            const F x = F(dense ? i / 8 : (i < groups ? i : 0)) * 4;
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
        for (unsigned mode : {0, 1, 2, 3, 4}) {
            if (mode == 4 ? groups != 4096 : (groups != 6145 && mode != 0)) continue;
            impl::BVH<F,I> b;
            b.settings.enableThreading = false;
            if (mode == 3) b.BuildAABB(boxes.data(), n);
            else b.BuildQuick(vertices.data(), n);
            if (mode == 4) {
                // All 4095 internal nodes precede the leaves. The first
                // slice defers all of them when the task count is two.
                using Node = typename impl::BVH<F,I>::BVHNode;
                std::vector<Node> ordered(2);
                ordered[0] = b.bvhNode[0];
                for (I i = 0; i < ordered.size(); ++i) {
                    if (i == 1 || ordered[i].isLeaf()) continue;
                    const I child = ordered[i].leftFirst;
                    ordered[i].leftFirst = I(ordered.size());
                    ordered.push_back(b.bvhNode[child]);
                    ordered.push_back(b.bvhNode[child+1]);
                }
                if (ordered.size() != b.usedNodes) std::abort();
                for (I i = 0; i < b.usedNodes; ++i)
                    if (i != 1) b.bvhNode[i] = ordered[i];
                if (!b.Save(cache, true)) std::abort();
            }
            b.context.spawn = nullptr;
            b.context.barrier = nullptr;
            b.context.parallel_for = mode == 1 ? nullptr : reverse;
            b.settings.enableThreading = mode != 2;
            auto snapshot = [&]() {
                emit(b.usedNodes);
                for (I j = 0; j < b.usedNodes; ++j) if (j != 1) {
                    auto& node = b.bvhNode[j];
                    for (int a = 0; a < 3; ++a) emit(node.aabbMin[a]);
                    for (int a = 0; a < 3; ++a) emit(node.aabbMax[a]);
                    emit(node.leftFirst);
                    emit(node.triCount);
                }
                for (I i = 0; i < n; ++i) emit(b.primIdx[i]);
            };
            for (I limit : {3, 7}) {
                b.FitLeafs(limit);
                snapshot();
            }
#ifdef CHECK_CUSTOM_SLICING
            b.Compact();
            snapshot();
#endif
        }
    }
}
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    cases<float, uint32_t, bvhvec4>(argv[1]);
    cases<double, uint64_t, bvhdbl3>(argv[2]);
}
