// The exact and binned spatial splitters both accumulate BinBox bounds.
// Disabling builder dispatch still leaves the target's BinBox helpers active.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>

template<class T> static void emit(T value) {
    if (std::fwrite(&value, sizeof(T), 1, stdout) != 1) std::abort();
}

template<class F, class I, class V> static void cases() {
    for (I n : {3, 8, 9, 20, 65, 50003}) {
        std::vector<V> vertices(3 * n);
        std::vector<I> faces(3 * n);
        for (int flat = 0; flat < 3; ++flat) for (bool flip : {false, true}) {
            if (n > 50000 && flat != 2) continue;
            // Each cluster consists of identical triangles, differing only
            // in the sign of the coordinate normal to the plane.
            for (I i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) {
                V& v = vertices[3 * i + k];
                v[flat] = ((i & 1) != 0) != flip ? F(0) : F(-0.);
                v[(flat + 1) % 3] = F(i < (n + 1) / 2 ? 0 : 32) + F(k == 1);
                v[(flat + 2) % 3] = F(k == 2);
                faces[3 * i + k] = 3 * (n - 1 - i) + k;
                emit(v.x); emit(v.y); emit(v.z);
            }
            for (bool indexed : {false, true}) {
                tinybvh::impl::BVH<F, I> tree;
                tree.settings.enableThreading = false;
                tree.settings.useSIMDifavailable = false;
                tree.settings.binnedBVH = true;
                if (n >= 65) tree.hqbvhbins = 13;
                if (indexed) tree.BuildHQ(vertices.data(), faces.data(), n);
                else tree.BuildHQ(vertices.data(), n);
                if (tree.usedNodes != 4 || tree.idxCount != n) std::abort();
                for (I i : {0, 2, 3}) {
                    const auto& b = tree.bvhNode[i];
                    for (int k = 0; k < 3; ++k) emit(b.aabbMin[k]);
                    for (int k = 0; k < 3; ++k) emit(b.aabbMax[k]);
                    emit(b.leftFirst); emit(b.triCount);
                }
                for (I i = 0; i < n; ++i) emit(tree.primIdx[i]);
            }
        }
    }
}

int main() {
    cases<double, uint64_t, tinybvh::bvhdbl3>();
    cases<float, uint32_t, tinybvh::bvhvec4>();
}
