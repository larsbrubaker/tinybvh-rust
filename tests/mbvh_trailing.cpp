// Partial trailing vertex records do not form a primitive in a sliced MBVH.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

template<class T> void emit(T x) {
    if (std::fwrite(&x, sizeof(T), 1, stdout) != 1) std::abort();
}

template<int M, class F, class I> void run() {
    using Tree = tinybvh::impl::MBVH<M,F,I>;
    using Vertex = typename Tree::Vertex;
    constexpr I n = 37;
    for (I extra = 0; extra <= 2; ++extra) {
        const I count = n * 3 + extra;
        std::vector<Vertex> vertices(2 * count);
        for (I i = 0; i < count; ++i) {
            auto& v = vertices[2*i];
            v.x = F(2*(i/3)) + F(i%3 == 1);
            v.y = F(i%3 == 2);
            v.z = i < n*3 ? F(i%7) : F(999);
        }
        Tree tree;
        tree.settings.enableThreading = false;
        tree.settings.useSIMDifavailable = false;
        tree.Build(typename Tree::Slice(vertices.data(), count, 2*sizeof(Vertex)));
        auto snapshot = [&] {
            emit(tree.usedNodes);
            emit(tree.SAHCost());
            for (I i = 0; i < tree.usedNodes; ++i) {
                const auto& a = tree.mbvhNode[i];
                for (int k = 0; k < 3; ++k) emit(a.aabbMin[k]);
                for (int k = 0; k < 3; ++k) emit(a.aabbMax[k]);
                emit(a.firstTri); emit(a.triCount); emit(a.childCount);
                for (unsigned k = 0; k < a.childCount; ++k) emit(a.child[k]);
            }
            if (tree.bvh.idxCount != n) std::abort();
            for (I i = 0; i < n; ++i) emit(tree.bvh.primIdx[i]);
        };
        snapshot();
        for (I i = 0; i < count; ++i)
            vertices[2*i].z = i < n*3 ? F(16 + i%11) : F(-999);
        tree.Refit();
        snapshot();
    }
}

int main() {
    run<4,float,uint32_t>();
    run<8,float,uint32_t>();
    run<4,double,uint64_t>();
    run<8,double,uint64_t>();
}
