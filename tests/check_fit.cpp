// CheckFit computes temporary bounds, but never repairs stale boxes.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

template<class T> void emit(T x) {
    if (std::fwrite(&x, sizeof(T), 1, stdout) != 1) std::abort();
}

template<class F, class I, class V> void check(I count) {
    std::vector<V> vertices(3 * count);
    for (I i = 0; i < count; ++i) {
        // Consecutive pairs share a centroid, leaving multi-primitive leaves.
        const I j = i / 2;
        for (I k = 0; k < 3; ++k) {
            auto& p = vertices[3 * i + k];
            p.x = F((j * 71) % 199) + F(k == 1);
            p.y = F((j * 67) % 223) + F(k == 2);
            p.z = F(j % 17);
        }
    }
    tinybvh::impl::BVH<F, I> binary;
    binary.settings.enableThreading = false;
    binary.BuildQuick(vertices.data(), count);
    tinybvh::impl::BVH_Verbose<F, I> tree;
    tree.ConvertFrom(binary);
    for (auto& v : vertices) v.z += F(32);
    auto snapshot = [&] {
        emit(tree.usedNodes);
        for (I i = 0; i < tree.usedNodes; ++i) {
            if (i == 1) continue;
            const auto& n = tree.bvhNode[i];
            for (int k = 0; k < 3; ++k) emit(n.aabbMin[k]);
            for (int k = 0; k < 3; ++k) emit(n.aabbMax[k]);
            emit(n.left); emit(n.right); emit(n.triCount); emit(n.firstTri); emit(n.parent);
        }
        for (I i = 0; i < count; ++i) emit(tree.primIdx[i]);
    };
    snapshot();
    I leaf = 0;
    while (!tree.bvhNode[leaf].isLeaf()) leaf = tree.bvhNode[leaf].left;
    const I subtree = leaf ? tree.bvhNode[leaf].parent : 0;
    for (I root : {leaf, subtree, I(0)}) {
        for (bool skip : {false, true}) {
            tree.CheckFit(root, skip);
            snapshot();
        }
    }
    tree.Refit(0, false);
    snapshot();
}

int main() {
    for (int n : {1, 257}) {
        check<float, uint32_t, tinybvh::bvhvec4>(n);
        check<double, uint64_t, tinybvh::bvhdbl3>(n);
    }
}
