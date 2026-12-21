// Include the original speedtest camera setup and innermost tiled loop.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#define INST_IDX_BITS 10
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;
template<typename T> void emit(T value) {
    if (fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
}
template<class Tree> void refits(Tree& tree, bvhvec4* data, uint32_t count) {
    tree.settings.enableThreading = false;
    tree.Build(data, count);
    for (int pass = 0; pass < 10; pass++) tree.Refit();
    emit(tree.SAHCost(0));
}
int main() {
    FILE* f = fopen("cpp-reference/testdata/cryteksponza.bin","rb");
    uint32_t n;
    if (!f || fread(&n,4,1,f) != 1) return 1;
    std::vector<bvhvec4> data(3*n);
    if (fread(data.data(),16,3*n,f) != 3*n) return 2;
    fclose(f);
    BVH tree;
    refits(tree,data.data(),n);
    { MBVH<4> four; refits(four,data.data(),n); }
    { MBVH<8> eight; refits(eight,data.data(),n); }

    // The upstream loop fills three identical batches with view zero.
    constexpr int i = 0;
    unsigned Nfull = 0, Nsmall = 0;
    std::vector<Ray> fullBatch[1], smallBatch[1];
    std::vector<RayEx> doubleBatch[1];
    fullBatch[0].resize(480*320*16);
    smallBatch[0].resize(480*320*2);
    doubleBatch[0].resize(480*320*2);
#include SPEEDTEST_CAMERA
    emit(Nfull);
    emit(Nsmall);
    for (const Ray& r : fullBatch[0]) {
        emit(r.D.x); emit(r.D.y); emit(r.D.z);
    }
    for (auto r : smallBatch[0]) {
        emit(tree.Intersect(r));
        emit(r.hit.t); emit(r.hit.u); emit(r.hit.v); emit(r.hit.prim);
    }

    std::vector<bvhdbl3> vertices(data.size());
    for (size_t j=0; j<data.size(); j++)
        vertices[j] = bvhdbl3(data[j].x, data[j].y, data[j].z);
    auto trace=[&](auto& bvh) {
        emit(bvh.SAHCost(0));
        for (auto r : doubleBatch[0]) {
            emit(bvh.Intersect(r));
            emit(r.hit.t); emit(r.hit.u); emit(r.hit.v); emit(r.hit.prim);
        }
    };
    {
        BVH_Double binary;
        binary.settings.enableThreading = false;
        binary.Build(vertices.data(),n);
        trace(binary);
    }
    BVH4_Double packed;
    packed.settings.enableThreading = false;
    packed.BuildHQ(vertices.data(),n);
    trace(packed);
}
