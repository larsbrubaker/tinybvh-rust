// A one-level BVH4 with explicit slab masks. Each leaf has four coincident
// primitives, so the winning ID reveals both child order and leaf tie order.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if (std::fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

// The checked dispatcher diagnoses NaN rays. Exercise the public direct
// kernels for that limit, using the same octant as the finite probes.
template<int O = 0, class Tree, class R> void direct(int oct, Tree& tree, R& ray) {
    if (oct == O) {
        constexpr bool x = O & 1, y = O & 2, z = O & 4;
        emit(uint8_t(tree.template IsOccludedOctant<x,y,z>(ray)));
        emit(int32_t(tree.template IntersectOctant<x,y,z>(ray)));
    } else if constexpr (O < 7) direct<O + 1>(oct, tree, ray);
}

template<class F, class I, class V> void run(const char* path) {
    using Tree = impl::BVH4_CPU<F,I>;
    using Node = typename Tree::BVHNode;
    using Leaf = typename Tree::BVHTri4Leaf;
    struct alignas(64) Data { Node root; Leaf leaves[4]; } data{};
    static_assert(sizeof(Data) == sizeof(Node) + 4*sizeof(Leaf));
    Tree tree;
    tree.triCount = tree.idxCount = 16;
    tree.usedBlocks = tree.allocatedBlocks = sizeof(Data) / 64;
    tree.aabbMin = V(-1,-1,0);
    tree.aabbMax = V(11,3,1);
    tree.bvh4Data = reinterpret_cast<typename Tree::CacheLine*>(&data);
    if (!tree.Save(path)) std::abort();
    // Only use the cache envelope to enter the Rust loader. Never compare
    // its object bytes. The packed records replace the initial payload.
    std::ifstream file(path, std::ios::binary);
    std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
    emit(uint32_t(bytes.size()));
    emit(uint32_t(sizeof(Data)));
    if (std::fwrite(bytes.data(),1,bytes.size(),stdout) != bytes.size()) std::abort();

    uint32_t maps[16][32] = {};
    for (int prim=0; prim<16; ++prim)
        maps[prim][prim*2] = maps[prim][prim*2+1] = ~0u;
    std::array<unsigned,4> order{0,1,2,3};
    bool first = true;
    do {
        auto& n = data.root;
        for (int rank=0; rank<4; ++rank) {
            n.perm[rank] = 0;
            for (int oct=0; oct<8; ++oct)
                n.perm[rank] |= (order[rank] ^ (oct & 3) ^ (oct >> 2)) << (2*oct);
        }
        // Probe all six slab operands independently on the first permutation.
        // Masked-out triangles still intersect, so only the bound can reject them.
        // At -2 all children overlap and the mask selects the triangles
        // within each leaf. The other triangles miss the ray in X.
        for (int plane=first ? -2 : -1; plane<(first ? 12 : 0); ++plane)
        for (int mask=0; mask<16; ++mask) for (int depth=0; depth<2; ++depth) {
            for (int j=0; j<4; ++j) {
                const F x = (plane != -1 || (mask & (1<<j))) ? -1 : 7;
                const F z = depth ? F(j)/4 : 0;
                n.xmin[j] = x; n.xmax[j] = x+4;
                n.ymin[j] = -1; n.ymax[j] = 3;
                n.zmin[j] = n.zmax[j] = z;
                if (plane >= 0) {
                    F* faces[] = {n.xmin,n.xmax,n.ymin,n.ymax,n.zmin,n.zmax};
                    const F nan = std::numeric_limits<F>::quiet_NaN();
                    const F inf = std::numeric_limits<F>::infinity();
                    if (!(mask & (1<<j))) faces[plane % 6][j] = depth ? -nan : nan;
                    else if (plane >= 6) faces[plane - 6][j] = (plane & 1) ? inf : -inf;
                }
                n.child[j] = Tree::LEAF_BIT | ((sizeof(Node)+j*sizeof(Leaf))/64);
                if (plane == -2) n.xmax[j] = 11;
                for (int k=0; k<4; ++k) {
                    const F left = plane == -2 && !(mask & (1<<k)) ? 7 : x;
                    data.leaves[j].SetData(V(left,-1,z),V(4,0,0),V(0,4,0),I(4*j+k),k);
                }
            }
            if (std::fwrite(&data,sizeof(data),1,stdout) != 1) std::abort();
            for (int oct=0; oct<8; ++oct) {
                const V d((oct&1)?0.125:-0.125,(oct&2)?0.25:-0.25,(oct&4)?1:-1);
                for (F limit : {F(4),F(8),std::numeric_limits<F>::quiet_NaN()}) {
                    impl::Ray<F,I> ray(V(-4*d.x,-4*d.y,-4*d.z),d,limit);
                    ray.instIdx = 73;
                    ray.hit.prim = 81; ray.hit.inst = 42;
                    ray.hit.u = F(-0.5); ray.hit.v = F(0.25);
                    if (limit != limit) direct(oct,tree,ray);
                    else {
                        emit(uint8_t(tree.IsOccluded(ray)));
                        emit(int32_t(tree.Intersect(ray)));
                    }
                    emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
                    emit(ray.hit.prim); emit(ray.hit.inst);
                    if (limit == 8) {
                        uint16_t shadows = 0, hits = 0;
                        for (int prim=0; prim<16; ++prim) {
                            tree.SetOpacityMicroMaps(maps[prim], 8);
                            impl::Ray<F,I> probe(V(-4*d.x,-4*d.y,-4*d.z),d,limit);
                            if (tree.IsOccluded(probe)) shadows |= 1u << prim;
                            tree.Intersect(probe);
                            if (probe.hit.t < limit) {
                                if (probe.hit.prim != I(prim)) std::abort();
                                hits |= 1u << prim;
                            }
                        }
                        tree.SetOpacityMicroMaps(nullptr, 0);
                        emit(shadows);
                        emit(hits);
                        // Intersect all 16 triangle masks with all 16 opacity
                        // masks. Every surviving triangle in a leaf ties.
                        if (plane == -2) for (unsigned visible=0; visible<16; ++visible) {
                            uint32_t map[32];
                            for (unsigned w=0; w<32; ++w)
                                map[w] = visible & (1u << ((w/2)%4)) ? ~0u : 0;
                            tree.SetOpacityMicroMaps(map,8);
                            impl::Ray<F,I> probe(V(-4*d.x,-4*d.y,-4*d.z),d,limit);
                            probe.hit.prim=81;
                            emit(int32_t(tree.Intersect(probe)));
                            emit(probe.hit.t); emit(probe.hit.prim);
                            tree.SetOpacityMicroMaps(nullptr,0);
                        }
                    }
                }
            }
        }
        first = false;
    } while (std::next_permutation(order.begin(),order.end()));
    // A single unit triangle at a time. Keep the other primitives allocated
    // so a closed edge may address a word past the nominal map.
    for (int lane=0; lane<4; ++lane) {
        auto& root = data.root;
        for (int j=0; j<4; ++j) {
            root.perm[j] = 0x5555u*j;
            root.xmin[j] = j ? 7 : -1; root.xmax[j] = 9;
            root.ymin[j] = -1; root.ymax[j] = 2;
            root.zmin[j] = root.zmax[j] = 0;
            for (int k=0; k<4; ++k)
                data.leaves[j].SetData(V(!j && lane==k ? 0 : 7,0,0),V(1,0,0),V(0,1,0),I(4*j+k),k);
        }
        if (std::fwrite(&data,sizeof(data),1,stdout) != 1) std::abort();
        for (unsigned n : {1,2,3,4,5,7,8,9,15,16,17,31,32,33,63,64,65,127,128,255,256}) {
            const unsigned stride = (n*n+31)/32;
            std::vector<std::pair<F,F>> points;
            for (unsigned k : {0u,1u,n/2,n-1,n}) {
                const F a = F(k)/F(n);
                for (F b : {std::nextafter(a,F(0)),a,std::nextafter(a,F(2))}) {
                    points.emplace_back(b,0);
                    points.emplace_back(0,b);
                    points.emplace_back(b,1-a);
                    points.emplace_back(a/2,b/2);
                }
            }
            emit(n);
            emit(uint32_t(points.size()));
            for (auto [u,v] : points) { emit(u); emit(v); }
            // Stripe p encodes bit p of (microtriangle index + 1).
            // Thus even index zero is distinguishable from a miss.
            std::vector<uint32_t> map(16*stride);
            for (unsigned bit=0; bit<17; ++bit) {
                std::fill(map.begin(),map.end(),0u);
                for (unsigned i=0; i<=(n+1)*(n+1); ++i)
                    map[lane*stride+i/32] |= (((i+1)>>bit)&1u) << (i%32);
                tree.SetOpacityMicroMaps(map.data(),n);
                for (auto [u,v] : points) {
                    impl::Ray<F,I> ray(V(u,v,1),V(0,0,-1),F(2));
                    ray.hit.prim = 81; ray.hit.u = F(-1); ray.hit.v = F(-2);
                    const bool shadow = tree.IsOccluded(ray);
                    const int cost = tree.Intersect(ray);
                    const auto idx = impl::tinybvh_opmap_index(u,v,n);
                    const bool expected = u+v <= F(1) && (((idx+1)>>bit)&1u);
                    if (shadow != expected || (ray.hit.t < F(2)) != expected ||
                        (expected && ray.hit.prim != I(lane))) std::abort();
                    emit(uint8_t(shadow)); emit(int32_t(cost));
                    emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v); emit(ray.hit.prim);
                }
            }
            tree.SetOpacityMicroMaps(nullptr,0);
        }
        emit(uint32_t(0));
        // Test both sides of the finite inactive-lane distance. A valid
        // triangle can be farther away when the caller supplies a large limit.
        const F sentinel = sizeof(F)==4 ? F(1e34f) : F(BVH_DBL_FAR);
        tree.SetOpacityMicroMaps(maps[lane],8);
        for (F z : {std::nextafter(sentinel,F(0)), sentinel, std::nextafter(sentinel,F(2)*sentinel)})
            for (F limit : {sentinel, F(2)*sentinel}) {
                impl::Ray<F,I> ray(V(F(.25),F(.25),z),V(0,0,-1),limit);
                ray.hit.prim=81; ray.hit.u=F(-1); ray.hit.v=F(-2);
                emit(z); emit(limit);
                emit(int32_t(tree.Intersect(ray)));
                emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v); emit(ray.hit.prim);
            }
        tree.SetOpacityMicroMaps(nullptr,0);
    }
    tree.bvh4Data = nullptr;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    run<float,uint32_t,bvhvec3>(argv[1]);
    run<double,uint64_t,bvhdbl3>(argv[1]);
}
