#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

template <typename T> void emit(const T &v) {
    if (fwrite(&v, sizeof(T), 1, stdout) != 1)
        std::abort();
}

void snapshot(BVH8_CWBVH &cw) {
    const auto &binary = cw.bvh8.bvh;
    emit(binary.usedNodes);
    for (unsigned i = 0; i < binary.usedNodes; i++) {
        if (i == 1)
            continue; // unused sibling slot
        const auto &node = binary.bvhNode[i];
        emit(node.aabbMin);
        emit(node.leftFirst);
        emit(node.aabbMax);
        emit(node.triCount);
    }
    emit(binary.idxCount);
    for (unsigned i = 0; i < binary.idxCount; i++)
        emit(binary.primIdx[i]);
    emit(cw.bvh8.usedNodes);
    for (unsigned i = 0; i < cw.bvh8.usedNodes; i++)
        emit(cw.SAHCost(i));
    emit(cw.opmapN);
    emit(cw.allocatedBlocks);
    emit(cw.allocatedTris);
    emit(cw.usedBlocks);
    for (unsigned i = 0; i < cw.usedBlocks; i++)
        emit(cw.bvh8Data[i]);
    emit(cw.usedTriBlocks);
    for (unsigned i = 0; i < cw.usedTriBlocks; i++)
        emit(cw.bvh8Tris[i]);
    for (unsigned i = 0; i < 256; i++) {
        Ray r(bvhvec3(float(i % 16) / 16, float(i / 16) / 16, 2),
              bvhvec3(i % 2 ? -0.f : .015625f, -.03125f, -1), i % 3 ? 4.f : 1.f);
        emit(uint32_t(cw.IsOccluded(r)));
        emit(cw.Intersect(r));
        emit(r.hit.t);
        emit(r.hit.u);
        emit(r.hit.v);
        emit(r.hit.prim);
    }
}
int main() {
    for (unsigned n : {1, 37, 127, 257, 509, 1021, 4097, 8193}) {
        BVH8_CWBVH tree;
        tree.settings.useSIMDifavailable = false;
        tree.settings.enableThreading = false;
        if (n > 1) {
            tree.c_trav = 1.75f;
            tree.c_int = .625f;
        }
        std::vector<bvhvec4> vertices(3 * n);
        std::vector<unsigned> indices(3 * n);
        uint32_t seed = 47;
        auto next = [&]() {
            seed = 1664525 * seed + 1013904223;
            return float(seed >> 16) / 65536;
        };
        for (unsigned i = 0; i < n; i++) {
            const float x = next(), y = next(), z = next();
            for (unsigned j = 3 * i; j < 3 * i + 3; j++) {
                auto &v = vertices[j];
                v.x = x + next() * .25f;
                v.y = y + next() * .25f;
                v.z = z + next() * .25f;
                v.w = 0;
                indices[j] = 3 * n - 1 - j;
            }
        }
        struct Record {
            bvhvec4 v, other;
        };
        std::vector<Record> records(3 * n);
        if (n == 127 || n == 1021 || n == 4097 || n == 8193) {
            for (unsigned j = 0; j < 3 * n; j++) {
                records[j].v = vertices[j];
                records[j].v.w = float(j);
            }
            BVH8_CWBVH::Slice slice(&records[0].v, 3 * n, sizeof(Record));
            if (n == 127)
                tree.Build(slice);
            else if (n == 1021)
                tree.BuildHQ(slice, indices.data(), n);
            else if (n == 4097)
                tree.Build(slice, indices.data(), n);
            else
                tree.BuildHQ(slice);
        } else if (n == 37)
            tree.Build(vertices.data(), indices.data(), n);
        else if (n == 509)
            tree.BuildHQ(vertices.data(), indices.data(), n);
        else if (n == 257)
            tree.BuildHQ(vertices.data(), n);
        else
            tree.Build(vertices.data(), n);
        std::vector<uint32_t> maps(2*n);
        tree.SetOpacityMicroMaps(maps.data(), 7);
        snapshot(tree);
        tree.Optimize(1, 8);
        snapshot(tree);
        tree.SetOpacityMicroMaps(nullptr, 0);
        tree.Optimize(3, 2);
        snapshot(tree);
    }
}
