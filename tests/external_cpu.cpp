// CPU ConvertFrom retains the caller's wide tree. The destination supplies
// its own quad costs, but the binary tree still optimizes at source costs.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;
#include "support/dynamic_snapshot.h"

template<int M, class F, class I, class V> void run() {
    using Cpu = std::conditional_t<M==4, impl::BVH4_CPU<F,I>, impl::BVH8_CPU<F,I>>;
    for (bool quads : {true, false}) for (I n : {37, 257}) {
        BVHContext ctx;
        ctx.malloc=[](size_t size,void*) {return memset(malloc64(size),0,size);};
        impl::MBVH<M,F,I> source(ctx);
        Cpu cpu(ctx);
        source.settings.enableThreading = cpu.settings.enableThreading = false;
        source.c_trav=1.75f; source.c_int=.625f;
        cpu.c_trav=.75f; cpu.c_int=1.125f;
        cpu.settings.discardIntermediates = true;
        std::vector<V> v(3*n);
        uint32_t seed=47;
        auto rnd=[&](){seed=1664525*seed+1013904223;return F(seed>>16)/65536;};
        for (I i=0;i<n;++i) {
            const F x=rnd(),y=rnd(),z=rnd();
            for (I j=3*i;j<3*i+3;++j) {
                v[j].x=x+rnd()/4; v[j].y=y+rnd()/4; v[j].z=z+rnd()/4;
            }
        }
        source.Build(v.data(),n);
        cpu.lQuads = quads;
        cpu.ConvertFrom(source);
        auto dump=[&](){
            auto& wide=[&]() -> auto& {
                if constexpr (M==4) return cpu.bvh4;
                else return cpu.bvh8;
            }();
            // Reacquire pointers if maintenance moved an allocation.
            source.ReferenceFrom(wide);
            if (source.lQuads != quads || source.bvh.lQuads) std::abort();
            emit(source.c_trav); emit(source.c_int);
            emit(source.bvh.c_trav); emit(source.bvh.c_int);
            emit(source.usedNodes); emit(source.bvh.idxCount);
            for (I i=0;i<source.bvh.idxCount;++i) emit(source.bvh.primIdx[i]);
            snapshot<M,F>(cpu);
        };
        dump();
        for (I j=0;j<3*n;++j) {
            v[j].x+=F(int(j%13)-6)/256;
            v[j].z-=v[j].y/4;
        }
        cpu.Refit(); dump();
        cpu.Optimize(3,8); dump();
    }
}

int main() {
    run<4,float,uint32_t,bvhvec4>();
    run<8,float,uint32_t,bvhvec4>();
    run<4,double,uint64_t,bvhdbl3>();
    run<8,double,uint64_t,bvhdbl3>();
}
