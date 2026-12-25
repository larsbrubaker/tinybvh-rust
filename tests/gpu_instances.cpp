// Capture the GPU instance builder, including its retained BVH2 after optimization.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;
template <typename T> void emit(T value) {
    if (fwrite(&value, sizeof(value), 1, stdout) != 1)
        abort();
}
void snapshot(BVH_GPU &gpu) {
    auto &b = gpu.bvh;
    for (auto *base : {static_cast<BVHBase *>(&gpu), static_cast<BVHBase *>(&b)}) {
        for (bool value : {base->isRefittable(), base->isRebuildable(), base->mayHaveHoles(),
                           base->hasOrderedNodes(), base->hasOpacityMicroMaps()})
            emit(uint8_t(value));
        emit(uint32_t(base->isOverAABBs()));
        emit(uint32_t(base->isOverIndices()));
        emit(base->triCount);
        emit(base->idxCount);
        emit(base->c_trav);
        emit(base->c_int);
    }
    for (bool value : {b.isTLAS(), b.isBLAS(), b.isIndexed(), b.hasCustomGeom()})
        emit(uint8_t(value));
    emit(gpu.orderedVerts.count);
    emit(b.usedNodes);
    for (unsigned i = 0; i < b.usedNodes; i++) {
        if (i == 1)
            continue;
        const auto &n = b.bvhNode[i];
        emit(n.aabbMin);
        emit(n.leftFirst);
        emit(n.aabbMax);
        emit(n.triCount);
        emit(gpu.SAHCost(i));
    }
    for (unsigned i = 0; i < b.idxCount; i++)
        emit(b.primIdx[i]);
    emit(gpu.allocatedNodes);
    emit(gpu.usedNodes);
    for (unsigned i = 0; i < gpu.usedNodes; i++)
        emit(gpu.bvhNode[i]);
}

int main() {
    bvhvec4 mesh[] = {bvhvec4(0,0,0,0), bvhvec4(1,0,0,0), bvhvec4(0,1,0,0)};
    BVH blas;
    blas.Build(mesh, 1);
    BVHBase *list[] = {&blas};
    for (unsigned mode = 0; mode < 5; ++mode) {
        for (unsigned n : {1, 127, 128, 10007}) {
            std::vector<BLASInstance> items(n);
            for (unsigned i = 0; i < n; ++i) {
                auto &v = items[i];
                v.blasIdx = 0;
                v.mask = 1u << (i % 32);
                const float x = n <= 128 ? 0 : i % 47;
                const float y = n <= 128 ? 0 : i % 31;
                const float z = n <= 128 ? 0 : i % 19;
                v.transform[3] = x;
                v.transform[7] = y;
                v.transform[11] = z;
                if (mode & 1) {
                    v.invTransform[3] = -x;
                    v.invTransform[7] = -y;
                    v.invTransform[11] = -z;
                    v.aabbMin = bvhvec3(x - .25f, y, z - .5f);
                    v.aabbMax = bvhvec3(x + 2, y + 1, z + .5f);
                }
            }
            BVH original;
            BVH_GPU gpu;
            gpu.settings.enableThreading = false;
            if (mode >= 2 && mode < 4) {
                gpu.c_trav = 2.75f;
                gpu.c_int = .625f;
                gpu.settings.keepSplitting = mode == 3;
            }
            // The null-list path has precomputed world bounds. No C++ queries
            // may dereference its absent BLAS list.
            if (mode == 4) {
                original.settings.enableThreading = false;
                original.c_trav = 2.75f;
                original.c_int = .625f;
                original.Build(items.data(), n, list, 1);
                gpu.ConvertFrom(original);
            } else {
                gpu.Build(items.data(), n, mode & 1 ? nullptr : list, mode & 1 ? 0 : 1);
            }
            snapshot(gpu);
            std::vector<uint32_t> maps(n, 1);
            gpu.SetOpacityMicroMaps(maps.data(), 1);
            gpu.Optimize(2, 4);
            snapshot(gpu);
        }
    }
}
