// Exercise non-owning references without ever letting an alias free storage.
// The external indexed tree and opacity maps outlive all referencing layouts.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

using namespace tinybvh;
template<class T> void emit(T value) {
    if (std::fwrite(&value,sizeof(value),1,stdout)!=1) std::abort();
}

template<class F,class I> void base(const impl::BVHBase<F,I>& tree) {
    emit(tree.CacheHeader());
    emit(uint8_t(tree.isRefittable()));
    emit(uint8_t(tree.isRebuildable()));
    emit(uint8_t(tree.mayHaveHoles()));
    emit(uint8_t(tree.hasOrderedNodes()));
    emit(uint8_t(tree.isOverAABBs()));
    emit(uint8_t(tree.isOverIndices()));
    emit(uint8_t(tree.hasOpacityMicroMaps()));
    emit(tree.c_trav); emit(tree.c_int);
    emit(tree.usedNodes); emit(tree.triCount); emit(tree.idxCount);
}

template<int M,class F,class I,class V> void check() {
    using Wide = impl::MBVH<M,F,I>;
    constexpr I n=37;
    std::vector<V> vertices(n*3);
    std::vector<I> faces(n*3);
    std::vector<uint32_t> maps(n,1);
    for (I i=0;i<3*n;i++) {
        auto& p=vertices[i];
        p.x=F(i/3)+F(i%3==1)/2;
        p.y=F(i%3==2);
        p.z=0;
        if constexpr (sizeof(F)==4) p.w=0;
        faces[i]=i;
    }
    auto snapshot=[](const Wide& w) {
        const auto& b=w.bvh;
        base<F,I>(w);
        base<F,I>(b);
        emit(uint8_t(w.ownBVH)); emit(w.leafPrimLimit); emit(uint8_t(w.lQuads));
        for (I i=0;i<w.usedNodes;i++) {
            const auto& x=w.mbvhNode[i];
            for (int k=0;k<3;k++) emit(x.aabbMin[k]);
            for (int k=0;k<3;k++) emit(x.aabbMax[k]);
            emit(x.firstTri); emit(x.triCount);
            for (auto c:x.child) emit(c);
            emit(x.childCount);
        }
        for (I i=0;i<b.usedNodes;i++) if(i!=1) {
            const auto& x=b.bvhNode[i];
            for (int k=0;k<3;k++) emit(x.aabbMin[k]);
            for (int k=0;k<3;k++) emit(x.aabbMax[k]);
            emit(x.leftFirst); emit(x.triCount);
        }
        for (I i=0;i<b.idxCount;i++) emit(b.primIdx[i]);
    };
    auto configure=[](Wide& w) {
        w.settings.useSIMDifavailable=false;
        w.settings.enableThreading=false;
        w.c_trav=2.5f; w.c_int=0.625f;
        w.leafPrimLimit=3;
        w.lQuads=true;
    };
    impl::BVH<F,I> external;
    external.settings.useSIMDifavailable=false;
    external.settings.enableThreading=false;
    external.c_trav=0.75f; external.c_int=2.25f;
    external.Build(vertices.data(),faces.data(),n);
    external.SetOpacityMicroMaps(maps.data(),1);

    Wide wide, alias;
    snapshot(wide);                                           // 0
    configure(wide);
    wide.ConvertFrom(external); snapshot(wide);                // 1
    alias.ReferenceFrom(wide); snapshot(alias);                // 2
    alias.DropReference({}); snapshot(alias);                  // 3
    Wide moved(std::move(wide)); snapshot(moved);              // 4
    snapshot(wide);                                           // 5
    wide.ReleaseOwnership(); snapshot(wide);                   // 6
    wide.Build(vertices.data(),n); snapshot(wide);             // 7
    alias.ReferenceFrom(wide); snapshot(alias);                // 8
    alias.DropReference({}); snapshot(alias);                  // 9
    wide=std::move(moved); snapshot(wide);                     // 10
    snapshot(moved);                                          // 11
    wide.Build(vertices.data(),n); snapshot(wide);             // 12
    Wide verify;
    configure(verify);
    verify.ConvertFrom(external); snapshot(verify);            // 13
    alias.ReferenceFrom(wide);
    alias.ReleaseOwnership(); snapshot(alias);                 // 14
    alias.ReleaseOwnership(); snapshot(alias);                 // 15
    snapshot(wide);                                           // 16
}
int main() {
    check<4,float,uint32_t,bvhvec4>();
    check<8,float,uint32_t,bvhvec4>();
    check<4,double,uint64_t,bvhdbl3>();
    check<8,double,uint64_t,bvhdbl3>();
}
