// Isolate the BVH8 child order. All leaves intersect at t=4 and each
// contains four overlapping triangles with distinct primitive IDs.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T value) {
    if (std::fwrite(&value,sizeof(value),1,stdout) != 1) std::abort();
}

template<class F, class I, class V> void run(const char* path) {
    using Tree = impl::BVH8_CPU<F,I>;
    using Node = typename Tree::BVHNode;
    using Leaf = typename Tree::BVHTri4Leaf;
    // The last block group is TinyBVH's mandatory null leaf.
    struct alignas(64) Data { Node root; Leaf leaves[9]; } data{};
    static_assert(sizeof(Data) == sizeof(Node) + 9*sizeof(Leaf));
    Tree tree;
    tree.triCount = tree.idxCount = 32;
    tree.usedBlocks = tree.allocatedBlocks = sizeof(Data) / 64;
    tree.aabbMin = V(-1,-1,-1);
    tree.aabbMax = V(11,3,1);
    tree.bvh8Data = reinterpret_cast<typename Tree::CacheLine*>(&data);
    auto& n = data.root;
    for (int j=0; j<8; ++j) {
        n.child[j] = Tree::LEAF_BIT | ((sizeof(Node)+j*sizeof(Leaf))/64);
        for (int k=0; k<4; ++k)
            data.leaves[j].SetData(V(-1,-1,0),V(4,0,0),V(0,4,0),I(4*j+k),k);
    }
    if (!tree.Save(path)) std::abort();
    std::ifstream file(path, std::ios::binary);
    std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
    emit(uint32_t(bytes.size()));
    emit(uint32_t(sizeof(Data)));
    if (std::fwrite(bytes.data(),1,bytes.size(),stdout) != bytes.size()) std::abort();

    // Make exactly one leaf opaque at a time. All four primitives
    // in each leaf have identical coverage at resolution eight.
    uint32_t maps[8][64] = {};
    for (unsigned lane=0; lane<8; ++lane)
        for (unsigned i=0; i<8; ++i) maps[lane][lane*8+i] = ~0u;

    // Only the bounds change. Deliberately miss some intersectable leaves
    // so incorrect admission or ordering can change the winning primitive.
    for (int mode=0; mode<14; ++mode) for (int mask=0; mask<256; ++mask) {
        for (int j=0; j<8; ++j) {
            const bool active = mask & (1<<j);
            const F x = active ? -1 : 7;
            // One to eight ULPs below 4 share an AVX2 sorting bucket.
            const F dz = mode == 1 ? F(2*(j+1))*std::numeric_limits<F>::epsilon() : 0;
            n.xmin[j] = x; n.xmax[j] = x+4;
            n.ymin[j] = -1; n.ymax[j] = 3;
            n.zmin[j] = -dz; n.zmax[j] = dz;
            if (mode>=2 && active) {
                F* faces[] = {n.xmin,n.xmax,n.ymin,n.ymax,n.zmin,n.zmax};
                const int face = (mode-2)%6;
                const F nan = std::numeric_limits<F>::quiet_NaN();
                const F inf = std::numeric_limits<F>::infinity();
                faces[face][j] = mode<8 ? (j%2 ? -nan : nan) : (face%2 ? inf : -inf);
            }
        }
        if (std::fwrite(&n,sizeof(F),48,stdout) != 48) std::abort();
        for (int oct=0; oct<8; ++oct) {
            const V d((oct&1)?0.125:-0.125,(oct&2)?0.25:-0.25,(oct&4)?1:-1);
            for (F limit : {F(4),F(8)}) {
                impl::Ray<F,I> ray(V(-4*d.x,-4*d.y,-4*d.z),d,limit);
                ray.instIdx = 73;
                ray.hit.prim = 81; ray.hit.inst = 42;
                ray.hit.u = F(-0.5); ray.hit.v = F(0.25);
                emit(uint8_t(tree.IsOccluded(ray)));
                emit(int32_t(tree.Intersect(ray)));
                emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
                emit(ray.hit.prim); emit(ray.hit.inst);
                if (limit == 8) {
                    uint8_t admitted = 0;
                    const impl::Ray<F,I> shadow(V(-4*d.x,-4*d.y,-4*d.z),d,limit);
                    for (unsigned lane=0; lane<8; ++lane) {
                        tree.SetOpacityMicroMaps(maps[lane], 8);
                        if (tree.IsOccluded(shadow)) admitted |= 1u << lane;
                        auto closest = shadow;
                        closest.hit.prim = 81;
                        tree.Intersect(closest);
                        // The four primitives overlap exactly. Preserve the
                        // precise winner within the isolated leaf, or the miss.
                        if (closest.hit.prim != 81 && closest.hit.prim / 4 != lane) std::abort();
                        emit(uint8_t(closest.hit.prim));
                    }
                    emit(admitted);
                    // Recover the full visit order. Hiding a winning leaf
                    // changes opacity only, never the original slab mask.
                    uint32_t remaining[64];
                    for (auto& word:remaining) word = ~0u;
                    tree.SetOpacityMicroMaps(remaining, 8);
                    uint8_t seen = 0;
                    for (;;) {
                        auto next = shadow;
                        next.hit.prim = 81;
                        tree.Intersect(next);
                        emit(uint8_t(next.hit.prim));
                        if (next.hit.prim == 81) break;
                        const unsigned lane = unsigned(next.hit.prim / 4);
                        if (lane >= 8 || (seen & (1u << lane))) std::abort();
                        seen |= 1u << lane;
                        for (unsigned i=0; i<8; ++i) remaining[8*lane+i] = 0;
                    }
                    if (seen != admitted) std::abort();
                    tree.SetOpacityMicroMaps(nullptr, 0);
                }
            }
        }
    }
    tree.bvh8Data = nullptr;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    run<float,uint32_t,bvhvec3>(argv[1]);
    run<double,uint64_t,bvhdbl3>(argv[1]);
}
