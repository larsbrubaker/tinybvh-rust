// BuildQuick numbering must be serial. Enable the worker pool only for
// MBVH conversion, where child IDs are assigned by a level prefix sum.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T value) {
    if (std::fwrite(&value,sizeof(T),1,stdout)!=1) std::abort();
}

template<int M, class F, class I, class V> void check() {
    constexpr I n=100003;
    std::vector<V> mesh(3*n);
    for (I i=0;i<n;i++) {
        F x=F(i%317), y=F(i/317), z=F(i%11)/8;
        for (I j=0;j<3;j++) {
            auto& v=mesh[3*i+j];
            v.x=x+(j==1 ? F(.5) : F(0));
            v.y=y+(j==2 ? F(.25) : F(0));
            v.z=z;
        }
    }
    impl::BVH<F,I> b;
    b.settings.enableThreading=false;
    b.BuildQuick(mesh.data(),n);
    impl::MBVH<M,F,I> w;
    w.settings.enableThreading=true;
    w.ConvertFrom(b);
    emit(w.usedNodes);
    for (I i=0;i<w.usedNodes;i++) {
        const auto& a=w.mbvhNode[i];
        for (int k=0;k<3;k++) emit(a.aabbMin[k]);
        emit(a.firstTri);
        for (int k=0;k<3;k++) emit(a.aabbMax[k]);
        emit(a.triCount);
        for (auto child:a.child) emit(child);
        emit(a.childCount);
    }
}

int main(int, char** argv) {
    if (argv[1][0]=='4') {
        if (argv[2][0]=='4') check<4,float,uint32_t,bvhvec4>();
        else check<8,float,uint32_t,bvhvec4>();
    } else {
        if (argv[2][0]=='4') check<4,double,uint64_t,bvhdbl3>();
        else check<8,double,uint64_t,bvhdbl3>();
    }
}
