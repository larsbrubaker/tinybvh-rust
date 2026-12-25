// Binary oracle for the pinned scalar BVH_DOBB. No renderer or window required.
#define TINYBVH_IMPLEMENTATION
#if !defined(__aarch64__)
#define TINYBVH_NO_SIMD
#endif
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;
template <typename T> void emit(const T &x) {
    if (fwrite(&x, sizeof(T), 1, stdout) != 1)
        std::abort();
}
int main() {
    BVH_DOBB::BVHNode node{};
    for (unsigned base : {0u, 1u, 0xffffffu, 0x1000000u, 0xabcdefffu, 0xffffffffu})
        for (unsigned r=0; r<256; r++) {
            node.SetChildBaseIndexRotation(base, uint8_t(r));
            emit(node.childBaseIndexRotation);
            emit(node.ChildBaseIndex());
            emit(node.Rotation());
        }
    const auto &lut = BVH_DOBB::GetLUT();
    for (unsigned i = 0; i < 104; i++) {
        emit(BVH_DOBB::GetLUTEntry(i));
        for (auto &r : lut.reprojections[i])
            for (int j = 0; j < 3; j++) {
                emit(r.axisIdx[j]);
                emit(r.sign[j]);
            }
    }
    emit(lut.azimuthAngles);
    // Report only the occupied value prefix. Each inserted value
    // appears in at least one matrix at its first occurrence.
    unsigned used = 0;
    for (const auto &matrix : lut.rotations)
        for (const auto &row : matrix.m)
            for (uint8_t index : row) {
                emit(index);
                if (index >= used) used = index + 1;
            }
    if (used > DOBB_MAX_ROTATION_VALUES) std::abort();
    emit(used);
    for (unsigned i = 0; i < used; ++i) emit(lut.rotationValues[i]);
    unsigned flags, n, rays;
    while (fread(&flags, 4, 1, stdin)) {
        if (!fread(&n, 4, 1, stdin) || !fread(&rays, 4, 1, stdin))
            return 1;
        struct Record {
            bvhvec4 v, pad;
        };
        std::vector<Record> records(3 * n);
        std::vector<bvhvec4> vertices(3 * n);
        std::vector<unsigned> indices(3 * n);
        for (unsigned i = 0; i < 3 * n; i++) {
            if (fread(&vertices[i], 12, 1, stdin) != 1)
                return 2;
            records[i].v = vertices[i];
            indices[i] = 3 * n - 1 - i;
        }
        BVH tree;
        MBVH<8> wide;
        BVH_DOBB b;
        b.settings.enableThreading = tree.settings.enableThreading = wide.settings.enableThreading = false;
        b.settings.useSIMDifavailable = tree.settings.useSIMDifavailable = false;
        if (flags & 32) b.c_trav = 3.5f, b.c_int = 1.25f;
        if (flags & 16) b.settings.useSIMDifavailable = true;
        b.forceInternalAABB = flags & 2;
        if (flags & 4) {
            tree.Build(vertices.data(), n);
            tree.SplitLeafs(3);
            wide.leafPrimLimit = 3;
            wide.ConvertFrom(tree);
            b.ConvertFrom(wide);
        } else if (flags & 8) {
            BVH::Slice s(&records[0].v, 3 * n, sizeof(Record));
            if (flags & 1)
                b.Build(s, indices.data(), n);
            else
                b.Build(s);
        } else if (flags & 1)
            b.Build(vertices.data(), indices.data(), n);
        else
            b.Build(vertices.data(), n);
        emit(b.usedNodes);
        for (unsigned i = 0; i < b.usedNodes; i++)
            emit(b.dobbNode[i]);
        for (unsigned i = 0; i < n; i++)
            emit(b.dobbPrimIdx[i]);
        for (unsigned i = 0; i < rays; i++) {
            float a[7];
            if (fread(a, 4, 7, stdin) != 7)
                return 3;
            Ray r(bvhvec3(a[0], a[1], a[2]), bvhvec3(a[3], a[4], a[5]), a[6]);
            emit(uint32_t(b.IsOccluded(r)));
            emit(b.Intersect(r));
            emit(r.hit.t);
            emit(r.hit.u);
            emit(r.hit.v);
            emit(r.hit.prim);
        }
    }
}
