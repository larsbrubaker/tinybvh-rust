#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <vector>
#include <fstream>
#include <algorithm>
#include <cstdio>
using namespace tinybvh;
template <class T> void emit(const T &value) {
    if (fwrite(&value, sizeof(T), 1, stdout) != 1)
        std::abort();
}
template <class F, class V, class B> void compare() {
    using I = decltype(B().triCount);
    // Singleton, coincident boxes, uneven groups and a large worker-sliced tree.
    for (unsigned n : {1, 19, 83, 4096, 20003}) {
        std::vector<V> boxes(2 * n);
        // The first 4096 faces of the upstream bunny provide nonuniform boxes.
        std::ifstream bunny;
        if (n == 4096) {
            bunny.open("cpp-reference/testdata/bunny.bin", std::ios::binary);
            bunny.seekg(4);
        }
        unsigned seed = 0x4713;
        for (unsigned i = 0; i < n; ++i) {
            for (int k = 0; k < 3; ++k) {
                seed = seed * 1664525u + 1013904223u;
                F a = n <= 19 ? F(0) : n == 83 ? F((i * 13 % 83) / 7) : F(seed >> 20);
                if (a == 0 && ((i + k) & 1))
                    a = -F(0);
                boxes[2 * i][k] = a;
                boxes[2 * i + 1][k] = a + F(1 + k);
            }
            if (n == 4096) {
                float tri[12];
                if (!bunny.read(reinterpret_cast<char *>(tri), sizeof(tri))) std::abort();
                for (int k = 0; k < 3; ++k) {
                    boxes[2*i][k] = F(std::min({tri[k], tri[4+k], tri[8+k]}));
                    boxes[2*i+1][k] = F(std::max({tri[k], tri[4+k], tri[8+k]}));
                }
            }
            for (int j : {0, 1})
                for (int k = 0; k < 3; ++k)
                    emit(boxes[2 * i + j][k]);
        }
        B tree;
        tree.settings.enableThreading = false;
        if (n == 4096) {
            tree.c_trav = 2.75f;
            tree.c_int = 0.625f;
        }
        tree.BuildAABB(boxes.data(), n);
        auto dump = [](const B &tree) {
            emit(tree.SAHCost());
            emit(I(tree.Depth()));
            emit(I(tree.LeafCount()));
            emit(I(tree.NodeCount()));
            emit(I(tree.PrimCount()));
            emit(tree.usedNodes);
            for (unsigned i = 0; i < tree.usedNodes; i++)
                if (i != 1) {
                    auto &node = tree.bvhNode[i];
                    for (int k = 0; k < 3; k++)
                        emit(node.aabbMin[k]);
                    emit(node.leftFirst);
                    for (int k = 0; k < 3; k++)
                        emit(node.aabbMax[k]);
                    emit(node.triCount);
                }
            for (I i = 0; i < tree.idxCount; i++)
                emit(tree.primIdx[i]);
        };
        dump(tree);
        tree.SplitLeafs(3);
        dump(tree);
        tree.Compact();
        dump(tree);
        tree.FitLeafs(5);
        dump(tree);
        tree.Compact();
        dump(tree);
        tree.MergeLeafs(13);
        dump(tree);
        tree.Optimize(2, 4, F(0.1));
        dump(tree);
        // The root now collapses. Compact leaves the backing pool intact.
        tree.FitLeafs(n);
        dump(tree);
        tree.Compact();
        dump(tree);
    }
}
int main() {
    compare<float, bvhvec4, BVH>();
    compare<double, bvhdbl3, BVH_Double>();
}
