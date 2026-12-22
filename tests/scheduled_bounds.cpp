// BuildFromBounds always enters the scalar binned builder, even with
// triangle-specific flags set. Inline jobs make physical pair order stable.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

template<class T> static void emit(T x) {
    if (std::fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

template<class F, class I> static void cases() {
    using B = impl::BVH<F,I>;
    using Inst = impl::BLASInstance<F,I>;
    using V = typename Inst::Vec3;
    using Vertex = typename B::Vertex;
    // AABBs, custom callbacks, updated and precomputed placements.
    for (int mode : {0,1,2,3,4,5}) {
        const I n = mode == 4 ? 49999 : 50000;
        B tree;
        tree.context.spawn = [](void (*job)(void*), const void* args, uint32_t, void*) {
            emit(uint8_t(1));
            job(const_cast<void*>(args));
        };
        tree.context.barrier = [](void*) { emit(uint8_t(2)); };
        tree.context.parallel_for = [](uint32_t, void (*)(uint32_t,void*), void*, void*) {
            std::abort();
        };
        tree.settings.enableThreading = mode != 5;
        tree.settings.keepSplitting = mode == 1;
        tree.settings.useFullSweep = tree.settings.useHPLOC = true;
        tree.settings.useSpatialSplits = tree.settings.usePresplitting = true;
        tree.settings.postOptimize = true;
        tree.c_trav = 1.75f;
        tree.c_int = 0.75f;
        std::vector<Vertex> boxes(2*n);
        for (I i = 0; i < n; ++i) for (I k = 0; k < 2; ++k) {
            auto& p = boxes[2*i+k];
            p.x = F(i%47)*2 + F(k);
            p.y = F(i%23)*2 + F(k);
            p.z = F(i%3)/8;
        }
        if (mode == 1 || mode == 4) {
            I next = 0;
            tree.customUserdata = &next;
            tree.Build([](I i, V& lo, V& hi, void* data) {
                if ((*static_cast<I*>(data))++ != i) std::abort();
                lo = V(F(i%47)*2, F(i%23)*2, F(i%3)/8);
                hi = lo + V(1,1,0);
            }, n);
            if (next != n) std::abort();
        } else if (mode == 2 || mode == 3) {
            Vertex triangle[3]{};
            triangle[1].x = triangle[2].y = 1;
            B blas;
            blas.BuildQuick(triangle, 1);
            impl::BVHBase<F,I>* bottom[] = {&blas};
            std::vector<Inst> items(n);
            for (I i = 0; i < n; ++i) {
                auto& p = items[i];
                p.blasIdx = 0;
                p.transform[3] = boxes[2*i].x;
                p.transform[7] = boxes[2*i].y;
                p.transform[11] = boxes[2*i].z;
                if (mode == 3) p.Update(&blas);
            }
            tree.Build(items.data(), n, mode == 2 ? bottom : nullptr, mode == 2 ? 1 : 0);
        } else tree.BuildAABB(boxes.data(), n);
        emit(uint8_t(0));
        emit(tree.usedNodes);
        for (I i = 0; i < tree.usedNodes; ++i) if (i != 1) {
            const auto& node = tree.bvhNode[i];
            for (int a = 0; a < 3; ++a) emit(node.aabbMin[a]);
            for (int a = 0; a < 3; ++a) emit(node.aabbMax[a]);
            emit(node.leftFirst);
            emit(node.triCount);
        }
        for (I i = 0; i < n; ++i) emit(tree.primIdx[i]);
    }
}

int main() {
    cases<float, uint32_t>();
    cases<double, uint64_t>();
}
