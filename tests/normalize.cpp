// The 1.9 compatibility switch affects ray construction, including the
// first reciprocal. No globals or compiler options change in the Rust API.
#define TINYBVH_IMPLEMENTATION
#define NORMALIZE_RAY_DIR
#include "tiny_bvh.h"
#include <cstdio>
#include <limits>
#include <vector>
using namespace tinybvh;
template<class T> void emit(T v) {
    if(std::fwrite(&v,sizeof(T),1,stdout)!=1) std::abort();
}
template<class F,class I,class V,class Vertex> void check() {
    using R=impl::Ray<F,I>;
    using Limits=std::numeric_limits<F>;
    std::vector<Vertex> mesh;
    FILE *file=std::fopen("cpp-reference/testdata/suzanne.bin","rb");
    uint32_t n;
    if(!file || fread(&n,4,1,file)!=1) std::abort();
    for(uint32_t j=0;j<n*3;j++) {
        float p[4];
        if(fread(p,4,4,file)!=4) std::abort();
        Vertex v{};
        v.x=p[0]; v.y=p[1]; v.z=p[2];
        mesh.push_back(v);
    }
    fclose(file);
    impl::BVH<F,I> binary;
    impl::BVH4_CPU<F,I> four;
    for(auto b:{static_cast<impl::BVHBase<F,I>*>(&binary),static_cast<impl::BVHBase<F,I>*>(&four)})
        b->settings.enableThreading=b->settings.useSIMDifavailable=false;
    binary.Build(mesh.data(),n);
    four.Build(mesh.data(),n);
    auto trace=[](auto& tree,R r) {
        emit(uint8_t(tree.IsOccluded(r)));
        emit(int32_t(tree.Intersect(r)));
        emit(r.hit.t); emit(r.hit.u); emit(r.hit.v);
        emit(r.hit.prim); emit(r.hit.inst);
    };
    uint32_t seed=0x53cdef9;
    auto rnd=[&](){seed=1664525u*seed+1013904223u;return F(seed)*F(1./2147483648.)-F(1);};
    for(unsigned i=0;i<4104;i++){
        V o(0,0,8), d(0,0,-1);
        switch(i){
        case 0: d=V(-0.,0.,-0.);break;
        case 1: d=V(Limits::denorm_min(),-Limits::min(),-0.);break;
        case 2: d=V(Limits::max(),1,-1);break;
        case 3: d=V(-0.,0.,-2);break;
        case 4: d=V(3,4,-12);break;
        case 5: d=V(0,0,-Limits::epsilon());break;
        case 6: d=V(0,Limits::epsilon(),-1);break;
        case 7: d=V(std::sqrt(Limits::min()),0,-std::sqrt(Limits::min()));break;
        default:
            for(int k=0;k<3;k++) {
                F side=((i-8)>>k)&1?1:-1;
                o[k]=-side*(F(6)+rnd()*3);
                d[k]=side*(F(6)+rnd()*2);
            }
            d=d*F(1+(i%13));
        }
        const F limit=i%5==0 ? F(8) : F(40);
        const uint32_t mask=seed ^ (i << 16);
        emit(o); emit(d); emit(limit); emit(mask);
        R r=i%2?R(o,d,limit,mask):R(o,d,limit);
        emit(r.D); emit(r.rD); emit(r.mask);
        trace(binary,r); trace(four,r);
    }
}
int main(){
    check<double,uint64_t,bvhdbl3,bvhdbl3>();
    check<float,uint32_t,bvhvec3,bvhvec4>();
}
