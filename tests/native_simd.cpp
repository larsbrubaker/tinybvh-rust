#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#if !defined(ENABLE_THREADED_BUILDS) || (!defined(BVH_USENEON) && !defined(BVH_USEAVX2))
#error "The native SIMD oracle requires a threaded NEON or AVX2 build"
#endif
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template <class T> static void emit(T x) {
    if (std::fwrite(&x, sizeof(x), 1, stdout) != 1)
        std::abort();
}

static void snapshot(BVH &tree) {
    emit(tree.idxCount);
    for (uint32_t i = 0; i < tree.idxCount; ++i)
        emit(tree.primIdx[i]);
    tree.settings.enableThreading = false;
    tree.Compact();
    emit(tree.usedNodes);
    for (uint32_t i = 0; i < tree.usedNodes; ++i) {
        if (i == 1) continue;
        const auto &node = tree.bvhNode[i];
        for (int k = 0; k < 3; ++k) emit(node.aabbMin[k]);
        for (int k = 0; k < 3; ++k) emit(node.aabbMax[k]);
        emit(node.leftFirst);
        emit(node.triCount);
    }
    for (uint32_t i = 0; i < tree.idxCount; ++i)
        emit(tree.primIdx[i]);
}

int main() {
    std::vector<bvhvec4> vertices(3 * 110013);
    for (uint32_t i = 0; i < 110013; ++i) {
        const uint32_t site = (i * 157) % 256;
        const float x = float(2 * (site % 16)), y = float(2 * (site / 16));
        vertices[3 * i] = bvhvec4(x, y, 0, 0);
        vertices[3 * i + 1] = bvhvec4(x + 1, y, 0, 0);
        vertices[3 * i + 2] = bvhvec4(x, y + 1, 0, 0);
    }
    for (uint32_t n : {50000u, 50001u, 110013u}) {
        for (bool threaded : {false, true}) {
            BVH tree;
            if (!tree.context.spawn || !tree.context.barrier || !tree.context.parallel_for)
                std::abort();
            tree.settings.enableThreading = threaded;
            tree.settings.useSIMDifavailable = true;
            tree.settings.binnedBVH = true;
            tree.Build(vertices.data(), n);
            // Capture the actual tie winners and permutation before renumbering.
            for (uint32_t i = 0; i < 256; ++i) {
                Ray ray(bvhvec3(2 * (i % 16) + 0.25f, 2 * (i / 16) + 0.25f, -1),
                        bvhvec3(0, 0, 1));
                emit(uint32_t(tree.Intersect(ray)));
                emit(ray.hit.t);
                emit(ray.hit.u);
                emit(ray.hit.v);
                emit(ray.hit.prim);
            }
            snapshot(tree);
        }
    }

    // The original count decides whether the enlarged range can be sliced.
    for (uint32_t i = 0; i < 50000; ++i) {
        const float x = float(2 * (i % 125)), y = float(2 * (i / 125 % 80));
        vertices[3 * i] = bvhvec4(x, y, 0, 0);
        vertices[3 * i + 1] = bvhvec4(x + (i % 200 ? 1.f : 128.f), y, 0, 0);
        vertices[3 * i + 2] = bvhvec4(x, y + 1, 0, 0);
    }
    for (uint32_t n : {49999u, 50000u}) {
        BVH tree;
        tree.settings.enableThreading = tree.settings.useSIMDifavailable = true;
        tree.settings.binnedBVH = tree.settings.usePresplitting = true;
        tree.settings.presplitFactor = 0.03f;
        tree.settings.presplitPostPass = false;
        tree.Build(vertices.data(), n);
        snapshot(tree);
    }
    const uint32_t n = 38 * 38 * 38;
    for (uint32_t i = 0; i < n; ++i) {
        const float x = float(2 * (i % 38)), y = float(2 * (i / 38 % 38)), z = float(2 * (i / 38 / 38));
        vertices[3 * i] = bvhvec4(x, y, z, 0);
        vertices[3 * i + 1] = bvhvec4(x + 1, y, z, 0);
        vertices[3 * i + 2] = bvhvec4(x, y + 1, z + 1, 0);
    }
    BVH tree;
    tree.settings.enableThreading = tree.settings.useSIMDifavailable = true;
    tree.settings.binnedBVH = false;
    tree.settings.bonsaiGridPrims = 1;
    tree.Build(vertices.data(), n);
    snapshot(tree);
}
