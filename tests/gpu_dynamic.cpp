#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;
template <class T> void emit(const T &value) {
    if (fwrite(&value, sizeof(value), 1, stdout) != 1)
        abort();
}

void snapshot(BVH_GPU &gpu) {
    const auto &source = gpu.bvh;
    emit(source.usedNodes);
    for (uint32_t i = 0; i < source.usedNodes; i++) {
        if (i == 1)
            continue; // reserved
        const auto &n = source.bvhNode[i];
        emit(n.aabbMin);
        emit(n.leftFirst);
        emit(n.aabbMax);
        emit(n.triCount);
        emit(gpu.SAHCost(i));
    }
    emit(source.idxCount);
    for (uint32_t i = 0; i < source.idxCount; ++i)
        emit(source.primIdx[i]);
    emit(gpu.allocatedNodes);
    emit(gpu.usedNodes);
    for (uint32_t i = 0; i < gpu.usedNodes; ++i)
        emit(gpu.bvhNode[i]);
    // The C++ converter returns before creating orderedVerts for a single leaf.
    emit(gpu.orderedVerts.count);
    if (!gpu.orderedVerts.count)
        return;
    for (uint32_t i = 0; i < gpu.orderedVerts.count; ++i)
        emit(gpu.orderedVerts[i]);
    for (int i = 0; i < 1024; i++) {
        Ray ray(bvhvec3(float(i % 32) / 32, float(i / 32) / 32, 2), bvhvec3(-0.f, 0, -1),
                i % 3 ? 4.f : 1.f);
        emit(uint8_t(gpu.IsOccluded(ray)));
        emit(gpu.Intersect(ray));
        emit(ray.hit.t);
        emit(ray.hit.u);
        emit(ray.hit.v);
        emit(ray.hit.prim);
        emit(ray.hit.inst);
    }
}

int main() {
    BVH_GPU::BVHNode node{};
    for (uint32_t n : {0u, 1u, 127u, 0x80000000u, 0xffffffffu}) {
        node.triCount = n;
        emit(uint8_t(node.isLeaf()));
    }
    for (int mode = 0; mode < 7; mode++) {
        uint32_t n = mode == 0 ? 1 : mode == 4 ? 8193 : mode == 5 ? 32769 : 1025;
        std::vector<bvhvec4> verts(n * 3);
        struct Record {
            bvhvec4 vertex, extra;
        };
        std::vector<Record> records(n * 3);
        std::vector<uint32_t> indices(n * 3);
        uint32_t seed = 47;
        auto randf = [&]() {
            seed = 1664525 * seed + 1013904223;
            return float(seed >> 16) / 65536;
        };
        for (uint32_t i = 0; i < n; i++) {
            float x = randf(), y = randf(), z = randf();
            for (uint32_t j = i * 3; j < i * 3 + 3; j++) {
                auto &v = verts[j];
                v.x = x + randf() / 4;
                v.y = y + randf() / 4;
                v.z = z + randf() / 4;
                v.w = 0;
                records[j].vertex = v;
                records[j].vertex.w = float(j) / 2;
                indices[j] = n * 3 - 1 - j;
            }
        }
        BVH original;
        BVH_GPU gpu;
        gpu.settings.enableThreading = original.settings.enableThreading = false;
        gpu.settings.useSIMDifavailable = original.settings.useSIMDifavailable = false;
        gpu.c_trav = 1.75f;
        gpu.c_int = .625f;
        BVH_GPU::Slice slice(&records[0].vertex, n * 3, sizeof(Record));
        if (mode < 2)
            gpu.Build(verts.data(), n);
        if (mode == 2)
            gpu.Build(verts.data(), indices.data(), n);
        if (mode == 3)
            gpu.BuildHQ(slice, indices.data(), n);
        if (mode == 4)
            gpu.BuildHQ(slice);
        if (mode >= 5) {
            original.c_trav = 1.5f;
            original.c_int = 1.25f;
            original.Build(verts.data(), n);
            if (mode == 6)
                gpu.c_trav = gpu.c_int = 1;
            gpu.ConvertFrom(original);
        }
        snapshot(gpu);
        if (mode) {
            gpu.Optimize(3, 8);
            snapshot(gpu);
            gpu.Optimize(2, 4);
            snapshot(gpu);
        }
    }
}
