// Compile each literal into the pinned header. The suffix on W_EPO
// controls the rounding of (1.0f - W_EPO) even in the double BVH.
#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>

template<class T> void emit(T x) {
    if (std::fwrite(&x, sizeof x, 1, stdout) != 1) std::abort();
}

template<class F, class I, class V> void cases() {
    for (unsigned mode = 0; mode < 6; ++mode) {
        for (I n : {1, 7, 129, 307}) {
            std::vector<V> vertices(3*n);
            std::vector<I> faces(3*n);
            for (I i = 0; i < n; ++i) for (I k = 0; k < 3; ++k) {
                auto &v = vertices[3*i+k];
                const F x = F(i % 17), y = F(i / 17);
                v.x = x + (k == 1 ? F(2.375) : F(0));
                v.y = y + (k == 2 ? F(1.625) : F(0));
                v.z = F(i % 5) / 16 + F(k) / 4;
                if (mode == 4) v.x = x, v.y = y, v.z = 0;
                if (mode == 5) v.x = v.y = v.z = 0;
                faces[3*i+k] = 3*(n-1-i)+k;
            }
            tinybvh::impl::BVH<F,I> b;
            b.settings.enableThreading = false;
            b.settings.useSIMDifavailable = false;
            b.settings.useSpatialSplits = mode == 3;
            b.c_int = mode == 2 ? 1.0f : 1.375f;
            b.c_trav = mode == 2 ? 1.0f : 0.875f;
            if (mode == 1) b.Build(vertices.data(), faces.data(), n);
            else if (mode == 2) b.BuildQuick(vertices.data(), n);
            else b.Build(vertices.data(), n);
            emit(b.NodeCount());
            emit(b.EPOCost());
            if (!b.bvhNode[0].isLeaf()) {
                emit(b.EPOCost(b.bvhNode[0].leftFirst));
                emit(b.EPOCost(b.bvhNode[0].leftFirst + 1));
            }
        }
    }
}

int main() {
    cases<float, uint32_t, tinybvh::bvhvec4>();
    cases<double, uint64_t, tinybvh::bvhdbl3>();
}
