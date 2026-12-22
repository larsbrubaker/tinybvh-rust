// Capture BuildAABB directly, including its retained BVH2 after optimization.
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
        emit(uint32_t(base->isOverAABBs()));
        emit(uint32_t(base->isOverIndices()));
        emit(base->triCount);
        emit(base->idxCount);
        emit(base->c_trav);
        emit(base->c_int);
    }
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
int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    auto *stream = fopen(argv[1], "rb");
    if (!stream)
        return 2;
    uint32_t n;
    while (fread(&n, sizeof(n), 1, stream) == 1) {
        std::vector<bvhvec4> boxes(2 * n);
        if (fread(boxes.data(), sizeof(bvhvec4), boxes.size(), stream) != boxes.size())
            abort();
        // Bounds-only optimization is shared by both Rust precisions.
        // Exercise the double BVH directly. BVH_GPU stores float nodes.
        std::vector<bvhdbl3> wide;
        for (const auto &b : boxes)
            wide.emplace_back(b.x, b.y, b.z);
        BVH_Double source;
        source.settings.enableThreading = false;
        source.BuildAABB(wide.data(), n);
        source.Optimize(3, 8);
        emit(source.usedNodes);
        for (uint64_t i = 0; i < source.usedNodes; ++i)
            if (i != 1) {
                const auto &node = source.bvhNode[i];
                emit(node.aabbMin);
                emit(node.leftFirst);
                emit(node.aabbMax);
                emit(node.triCount);
                emit(source.SAHCost(i));
            }
        for (uint64_t i = 0; i < source.idxCount; ++i)
            emit(source.primIdx[i]);
        for (unsigned mode : {0, 1, 2}) {
            BVH_GPU gpu;
            gpu.settings.enableThreading = false;
            if (mode) {
                gpu.c_trav = 2.75f;
                gpu.c_int = .625f;
                gpu.settings.keepSplitting = mode == 2;
                gpu.settings.useHPLOC = true;
                gpu.settings.useSpatialSplits = true;
                gpu.settings.postOptimize = true;
            }
            gpu.BuildAABB(boxes.data(), n);
            snapshot(gpu);
            gpu.Optimize(3, 8);
            snapshot(gpu);
            gpu.Optimize(2, 4);
            snapshot(gpu);
        }
    }
    fclose(stream);
}
