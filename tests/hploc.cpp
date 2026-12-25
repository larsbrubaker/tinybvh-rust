// Exercise the public builder and serialize only initialized fields.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if (std::fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

template<class F, class I, class Vertex> void trees() {
    for (unsigned pattern=0; pattern<7; ++pattern)
    for (unsigned size=1; size<=69; ++size) {
        if (pattern>=5 && size!=69) continue;
        const unsigned large[]={16385,16385,16385,50001,16385,8192,8193};
        const unsigned n=size==69 ? large[pattern] : size;
        std::vector<Vertex> mesh(3*n);
        uint32_t seed=0xa916b83du;
        auto sample=[&]() {
            seed=seed*1664525u+1013904223u;
            return F(seed>>8)/F(16777216);
        };
        for (unsigned i=0; i<n; ++i) {
            const unsigned j=(i*37)%n;
            for (unsigned k=0; k<3; ++k) {
                auto& v=mesh[i*3+k];
                v.x=F(k==1); v.y=F(k==2); v.z=(i&1) ? -F(0) : F(0);
                if (pattern==1) v.x+=F(j);
                if (pattern==2) { v.x+=F(j%8); v.y+=F(j/8); }
                if (pattern==3) { v.x+=sample(); v.y+=sample(); v.z=sample(); }
                if (pattern==4) { v.x=F(j%4); v.y=F(j%5); v.z=F(j%7); }
                // Isolate a singleton at either end of Morton order.
                if (pattern>=5 && i==0) v.x+=pattern==5 ? F(-32) : F(32);
                emit(v.x); emit(v.y); emit(v.z);
            }
        }
        impl::BVH<F,I> b;
        b.settings.enableThreading=false;
        b.settings.useHPLOC=true;
        b.Build(mesh.data(),n);
        emit(b.usedNodes);
        for (I j=0; j<b.usedNodes; ++j) if (j!=1) {
            const auto& node=b.bvhNode[j];
            for (int k=0;k<3;++k) emit(node.aabbMin[k]);
            for (int k=0;k<3;++k) emit(node.aabbMax[k]);
            emit(node.leftFirst); emit(node.triCount);
        }
        for (I j=0; j<n; ++j) emit(b.primIdx[j]);
    }
}

int main() {
    trees<double,uint64_t,bvhdbl3>();
    trees<float,uint32_t,bvhvec4>();
}
