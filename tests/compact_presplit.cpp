#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T value) {
    if (std::fwrite(&value, sizeof(T), 1, stdout) != 1) std::abort();
}

template<class F, class I> void check(bool indexed, bool sweep) {
    using B = impl::BVH<F,I>;
    using P = typename B::Vec3;
    using V = typename B::Vertex;
    constexpr I n = 37;
    std::vector<V> vertices;
    std::vector<I> faces;
    // The first n triples form the build input. Give both Save and Load
    // real storage through the largest possible fragment count.
    for (I i=0; i<3*n; ++i) {
        I j = i % n;
        for (auto p : {P(j*2,0,0),P(j*2+F(1.5),0,0),P(j*2,1,0)}) {
            vertices.emplace_back(p);
            if constexpr (sizeof(F)==4) vertices.back().w=0;
        }
        for (I k=0; k<3; ++k) faces.push_back(3*j+k);
    }
    B tree;
    tree.settings.usePresplitting = true;
    tree.settings.presplitFactor = 1.5f;
    tree.settings.presplitPostPass = true;
    tree.settings.useFullSweep = sweep;
    tree.settings.useSIMDifavailable = false;
    tree.settings.enableThreading = false;
    tree.c_trav = 3.f; // keep sibling fragments in the same leaf
    typename B::Slice slice(vertices.data(),3*n,sizeof(V));
    if (indexed) tree.Build(slice,faces.data(),n);
    else tree.Build(slice);
    tree.Compact();
    if (tree.idxCount < n || tree.idxCount >= tree.triCount || tree.triCount > 3*n)
        std::abort();
    if (!tree.Save("embedded",true) || !tree.Save("external",false)) std::abort();
    B loaded, slot;
    typename B::Slice none(nullptr,0,0);
    if (!loaded.Load("embedded",none)) std::abort();
    bool ok = indexed ? slot.Load("external",slice,faces.data(),tree.triCount)
                      : slot.Load("external",vertices.data(),tree.triCount);
    if (!ok || !slot.Save("padded",true)) std::abort();
    for (B* source : {&loaded,&slot}) for (I i=0; i<=n; ++i) {
        impl::Ray<F,I> ray(P(i*2+F(.125),F(.25),3),P(0,0,-1),F(7));
        emit(uint8_t(source->IsOccluded(ray)));
        emit(source->Intersect(ray));
        emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
        emit(ray.hit.prim); emit(ray.hit.inst);
    }
}

int main(int, char** argv) {
    bool indexed = argv[2][0]=='1', sweep = argv[3][0]=='1';
    if (argv[1][0]=='4') check<float,uint32_t>(indexed,sweep);
    else check<double,uint64_t>(indexed,sweep);
}
