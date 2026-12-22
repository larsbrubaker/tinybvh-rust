#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template <class T> static void emit(T value) {
    if (std::fwrite(&value, sizeof value, 1, stdout) != 1)
        std::abort();
}
static void reverse(uint32_t n, void (*fn)(uint32_t, void *), void *payload, void *) {
    emit(n);
    while (n) {
        emit(--n);
        fn(n, payload);
    }
}
template <class F, class I, class V> static void cases() {
    for (int mode = 0; mode < 8; ++mode) {
        const I n = mode == 0 ? 8191 : mode == 1 ? 8192 : 16387;
        std::vector<V> mesh(3 * n);
        uint32_t seed = 289;
        auto sample = [&]() {
            seed = 1664525u * seed + 1013904223u;
            return F(seed >> 16) / 65536;
        };
        for (I i = 0; i < n; i++) {
            const F x = F(i % 257) + sample(), y = F(i / 257) + sample(), z = F(i % 13) + sample();
            for (I j = 0; j < 3; j++) {
                auto &v = mesh[i * 3 + j];
                v.x = x + sample();
                v.y = y + sample();
                v.z = z + sample();
                if (mode <= 1 || mode == 3) {
                    v.x = F(i * 2 + (j == 1));
                    v.y = F(j == 2);
                    v.z = F(0);
                }
            }
        }
        impl::BVH<F, I> b;
        b.settings.enableThreading = false;
        std::vector<V> boxes(2 * n);
        if (mode == 7) {
            for (I i = 0; i < n; ++i)
                for (int j = 0; j < 2; ++j) {
                    V &v = boxes[2 * i + j];
                    v.x = F(i % 257 + j);
                    v.y = F(i / 257 + j);
                    v.z = F(i % 13);
                }
            b.BuildAABB(boxes.data(), n);
        } else
            b.BuildQuick(mesh.data(), n);
        BVHContext ctx;
        ctx.spawn = nullptr;
        ctx.barrier = nullptr;
        ctx.parallel_for = mode == 5 ? nullptr : reverse;
        if (mode <= 2) {
            impl::BVH_Verbose<F, I> v;
            v.ConvertFrom(b);
            v.context = ctx;
            v.settings.enableThreading = true;
            v.Optimize(4, 3, F(1000000));
            emit(0u);
            emit(v.usedNodes);
            for (I i = 0; i < v.usedNodes; i++) {
                const auto &node = v.bvhNode[i];
                for (int k = 0; k < 3; k++)
                    emit(node.aabbMin[k]);
                for (int k = 0; k < 3; k++)
                    emit(node.aabbMax[k]);
                emit(node.left);
                emit(node.right);
                emit(node.triCount);
                emit(node.firstTri);
                emit(node.parent);
            }
            for (I i = 0; i < n; i++)
                emit(v.primIdx[i]);
        } else {
            b.context = ctx;
            b.settings.enableThreading = mode != 4;
            b.Optimize(mode == 6 ? 0 : 3, 0, F(0));
            emit(0u);
            emit(b.usedNodes);
            for (I i = 0; i < b.usedNodes; i++)
                if (i != 1) {
                    const auto &node = b.bvhNode[i];
                    for (int k = 0; k < 3; k++)
                        emit(node.aabbMin[k]);
                    for (int k = 0; k < 3; k++)
                        emit(node.aabbMax[k]);
                    emit(node.leftFirst);
                    emit(node.triCount);
                }
            for (I i = 0; i < n; i++)
                emit(b.primIdx[i]);
        }
    }
}
int main() {
    cases<float, uint32_t, bvhvec4>();
    cases<double, uint64_t, bvhdbl3>();
}
