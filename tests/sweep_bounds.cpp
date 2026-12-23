// Compare physical node order in serial BuildFullSweep, including slot 1,
// which the pinned builder explicitly zeroes before construction.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>

template<class T> static void emit(T value) {
    if (std::fwrite(&value, sizeof value, 1, stdout) != 1) std::abort();
}

template<class F, class I, class V> static void cases() {
    for (int mode : {1, 2, 3, 512, 4097, 16385, -1, -2, -3, -4}) {
        const I n = mode < 0 ? 2 : I(mode);
        std::vector<V> vertices(3 * n);
        // Duplicate pairs are far apart. Each grid point also has two
        // different extents with identical centroid keys on every axis.
        for (I i = 0; i < n; ++i) {
            const I j = (i * 131) % n / 2;
            const I cell = j / 2;
            const F x = F(cell % 16), y = F((cell / 16) % 8);
            const F z = n == 4097 ? F(cell / 128) : (j & 1 ? F(0) : F(-0.0));
            const F w = (j & 1) ? F(0) : F(0.25);
            const F h = (j & 1) ? F(0.375) : F(0.125);
            for (I k = 0; k < 3; ++k) {
                V& v = vertices[3*i+k];
                v.x = k == 1 ? x + w : x - w;
                v.y = k == 2 ? y + h : y - h;
                v.z = z;
                // Vary which axis is usable first. The last pair
                // has no usable axis and exercises the forced fallback.
                if (mode < 0) {
                    v.x = mode == -1 ? F(8*(1-i)+(k==1)) : F(-0.0);
                    v.y = mode >= -2 ? F(8*i+(k==2)) : F(0);
                    v.z = mode >= -3 ? F(8*(1-i)+(k==1)) : F(0);
                }
                if (mode == 16385 && i % 5 == 0) v.x += F(1024);
                emit(v.x); emit(v.y); emit(v.z);
            }
        }
        for (bool force : {false, true}) {
            tinybvh::impl::BVH<F,I> tree;
            tree.settings.enableThreading = false;
            tree.settings.useFullSweep = true;
            tree.settings.useSIMDifavailable = false;
            tree.settings.keepSplitting = force;
            tree.Build(vertices.data(), n);
            emit(tree.usedNodes);
            for (I i = 0; i < tree.usedNodes; ++i) {
                const auto& b = tree.bvhNode[i];
                for (int k = 0; k < 3; ++k) emit(b.aabbMin[k]);
                for (int k = 0; k < 3; ++k) emit(b.aabbMax[k]);
                emit(b.leftFirst); emit(b.triCount);
            }
            for (I i = 0; i < n; ++i) emit(tree.primIdx[i]);
        }
    }
}
int main() {
    cases<float, uint32_t, tinybvh::bvhvec4>();
    cases<double, uint64_t, tinybvh::bvhdbl3>();
}
