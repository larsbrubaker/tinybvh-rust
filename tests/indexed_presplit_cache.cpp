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

template<class F, class I, class V> void check(bool sweep) {
    using B = impl::BVH<F,I>;
    using P = typename B::Vec3;
    constexpr I n = 37;
    std::vector<V> vertices;
    std::vector<I> faces;
    for (I i=0; i<n; ++i) {
        for (auto p : {P(i*2,0,0),P(i*2+F(1.5),0,0),P(i*2,1,0)}) {
            vertices.emplace_back(p);
            if constexpr (sizeof(F)==4) vertices.back().w=0;
        }
        for (I k=0; k<3; ++k) faces.push_back(3*i+k);
    }
    // Save reads three indices per fragment. Provide real backing storage
    // with distinguishable valid faces beyond the n triangles passed to Build.
    for (I i=0; i<2*n; ++i)
        for (I k=0; k<3; ++k) faces.push_back(3*(n-1-i%n)+k);
    B tree;
    tree.settings.usePresplitting=true;
    tree.settings.presplitFactor=1.5f;
    tree.settings.useFullSweep=sweep;
    tree.settings.useSIMDifavailable=false;
    tree.settings.enableThreading=false;
    typename B::Slice slice(vertices.data(),3*n,sizeof(V));
    tree.Build(slice,faces.data(),n);
    if (tree.triCount<=n || tree.triCount>faces.size()/3) std::abort();
    if (!tree.Save("embedded",true) || !tree.Save("external",false)) std::abort();
    B loaded, slot;
    typename B::Slice none(nullptr,0,0);
    if (!loaded.Load("embedded",none) || slot.Load("external",slice,faces.data(),n)
        || !slot.Load("external",slice,faces.data(),tree.triCount)) std::abort();
    for (B* source : {&tree,&loaded,&slot}) for (I i=0; i<=n; ++i) {
        impl::Ray<F,I> ray(P(i*2+F(.125),F(.25),3),P(0,0,-1),F(7));
        emit(uint8_t(source->IsOccluded(ray)));
        emit(source->Intersect(ray));
        emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
        emit(ray.hit.prim); emit(ray.hit.inst);
    }
}

int main(int, char** argv) {
    bool sweep = argv[2][0]=='1';
    if (argv[1][0]=='4') check<float,uint32_t,bvhvec4>(sweep);
    else check<double,uint64_t,bvhdbl3>(sweep);
}
