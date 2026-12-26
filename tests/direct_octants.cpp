// Explicit template signs are independent of the ray direction. Calling
// Intersect() instead would throw away the mismatched-sign cases.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <iterator>
#include <limits>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if (std::fwrite(&x,sizeof(x),1,stdout)!=1) std::abort();
}

template<int O, class Tree, class R> void direct(Tree& tree, R ray) {
    constexpr bool x=(O&1)!=0, y=(O&2)!=0, z=(O&4)!=0;
    emit(uint8_t(tree.template IsOccludedOctant<x,y,z>(ray)));
    emit(int32_t(tree.template IntersectOctant<x,y,z>(ray)));
    emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
    emit(ray.hit.prim); emit(ray.hit.inst);
}

template<int O, class Four, class Eight, class R> void trace(Four& four, Eight& eight, R ray) {
    direct<O>(four,ray);
    direct<O>(eight,ray);
    if constexpr (O<7) trace<O+1>(four,eight,ray);
}

template<class F,class I,class V,class Vertex> void run() {
    auto file=std::fopen("cpp-reference/testdata/suzanne.bin","rb");
    uint32_t count;
    if (!file || std::fread(&count,4,1,file)!=1) std::abort();
    std::vector<Vertex> mesh(3*count);
    for (auto& v:mesh) {
        float p[4];
        if (std::fread(p,4,4,file)!=4) std::abort();
        v.x=p[0]; v.y=p[1]; v.z=p[2];
    }
    std::fclose(file);
    impl::BVH4_CPU<F,I> four;
    impl::BVH8_CPU<F,I> eight;
    four.settings.enableThreading=four.settings.useSIMDifavailable=false;
    eight.settings.enableThreading=eight.settings.useSIMDifavailable=false;
    four.Build(mesh.data(),I(count));
    eight.Build(mesh.data(),I(count));
    uint32_t seed=0x53cdef9;
    auto rnd=[&](){seed=1664525u*seed+1013904223u;return F(seed>>16)/32768-1;};
    // Each extra limit exercises all eight direction octants. A negative
    // limit still visits the root in tinybvh_wide_intersect.
    const F limits[] = {F(-1), -std::numeric_limits<F>::min(), F(-0.), F(0),
                        -std::numeric_limits<F>::infinity()};
    for (unsigned i=0;i<1024+8*std::size(limits);i++) {
        V o(0,0,8), d(0,0,-1);
        for (int k=0;k<3;k++) {
            F sign=(i>>k)&1 ? 1 : -1;
            d[k]=sign*(F(6)+rnd()*2);
            o[k]=-d[k]+rnd()/2;
            if (i<24 && k==int(i/8)) d[k]=sign*F(0), o[k]=F(0);
            if (i>=24 && i<48 && k!=int((i-24)/8)) d[k]=sign*F(0), o[k]=F(-0.);
            emit(o[k]); emit(d[k]);
        }
        const F limit=i>=1024 ? limits[(i-1024)/8] : i%9==0 ? F(0.25) : i%5==0 ? F(1) : F(8);
        emit(limit);
        impl::Ray<F,I> ray(o,d,limit);
        // The ID of a previous hit is independent of the current object.
        ray.instIdx = i % 3 ? ~I(i) : 0;
        ray.hit.inst = I(42 + i);
        emit(ray.instIdx);
        trace<0>(four,eight,ray);
        ray.SetHitPrim(~I(i*17));
        emit(ray.hit.prim); emit(ray.hit.inst);
    }
    // Orthographic batches with distinct origins and per-ray cutoffs.
    // The penultimate batch changes the sign of zero on its last ray, then
    // points that ray away from the mesh in the next batch.
    // Leave a guard word for triangle-edge microindices. Repeat each
    // batch on the same hierarchy with partial and clear coverage.
    std::vector<uint32_t> maps(2*count+1), clear(2*count+1);
    for (uint32_t j=0;j<maps.size();j++) maps[j]=0x5a3c9741u^(j*0x9e3779b9u);
    for (unsigned batch=0;batch<10;batch++) {
        for (unsigned i=0;i<1025;i++) {
            V d((batch&1)?F(.25):F(-.25),(batch&2)?F(.125):F(-.125),(batch&4)?F(1):F(-1));
            if (batch>=8) d=V(F(0),F(-0.),F(-1));
            V o(F(i%32)/16-1-4*d.x,F(i/32)/16-1-4*d.y,-4*d.z);
            if (i==1024 && batch>=8) {
                o=V(0,0,4);
                d.x=F(-0.);
                if (batch==9) d.z=F(1);
            }
            const F limit = i%7 ? F(8) : F(1);
            for (int k=0;k<3;k++) { emit(o[k]); emit(d[k]); }
            emit(limit);
            impl::Ray<F,I> ray(o,d,limit);
            // Misses must preserve a previous hit. A closer triangle
            // replaces the ID and both barycentric coordinates.
            ray.instIdx=I(i+1);
            ray.hit.u=F(-0.5); ray.hit.v=F(0.25);
            ray.hit.prim=I(37); ray.hit.inst=I(42);
            auto query = [&](auto r) {
                emit(uint8_t(four.IsOccluded(r)));
                emit(int32_t(four.Intersect(r)));
                emit(r.hit.t); emit(r.hit.u); emit(r.hit.v);
                emit(r.hit.prim); emit(r.hit.inst);
            };
            query(ray);
            for (auto n : {7u,8u}) {
                four.SetOpacityMicroMaps(maps.data(),n);
                query(ray);
            }
            four.SetOpacityMicroMaps(clear.data(),8);
            query(ray);
            four.SetOpacityMicroMaps(nullptr,0);
        }
    }
}

int main() {
    run<double,uint64_t,bvhdbl3,bvhdbl3>();
    run<float,uint32_t,bvhvec3,bvhvec4>();
}
