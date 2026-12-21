// The owner of both layers retains its opacity maps when rebuilt after
// a move. External conversion follows a different path in mbvh_ownership.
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
    constexpr I n=257;
    struct Pair { V point, padding; };
    std::vector<V> mesh(3*n);
    std::vector<Pair> records(3*n);
    std::vector<I> faces(3*n);
    std::vector<uint32_t> maps(n,0);
    uint32_t seed=1027;
    auto sample=[&]() {seed=1664525u*seed+1013904223u; return F(seed>>16)/65536;};
    for(I i=0;i<3*n;++i) {
        auto& v=mesh[i];
        v.x=sample(); v.y=sample(); v.z=sample();
        if constexpr(sizeof(F)==4) v.w=0;
        records[i].point=v;
        records[i].point.z=v.x-F(2)*v.y;
        faces[i]=(i+1)%(3*n);
    }
    typename Wide::Slice slice(&records[0].point,3*n,sizeof(Pair));
    Wide wide;
    wide.settings.enableThreading=wide.bvh.settings.enableThreading=false;
    wide.settings.useSIMDifavailable=wide.bvh.settings.useSIMDifavailable=false;
    wide.c_trav=wide.bvh.c_trav=1.25f;
    wide.c_int=wide.bvh.c_int=0.875f;
    wide.lQuads=true;
    wide.leafPrimLimit=4;
    wide.bvh.Build(mesh.data(),n);
    using P=typename Wide::Vec3;
    typename Wide::Ray probe(P(F(.5),F(.5),2),P(0,0,-1),F(4));
    if (!wide.bvh.IsOccluded(probe)) std::abort();
    wide.bvh.SetOpacityMicroMaps(maps.data(),4);
    wide.ConvertFrom(wide.bvh);
    snapshot(wide);
    Wide moved(std::move(wide));
    snapshot(moved);
    snapshot(wide);
    wide.Build(mesh.data(),faces.data(),n); snapshot(wide);
    wide.Build(slice); snapshot(wide);
    wide.Build(slice,faces.data(),n); snapshot(wide);
    wide.BuildHQ(slice); snapshot(wide);
    wide.BuildHQ(slice,faces.data(),n); snapshot(wide);
    wide.BuildHQ(mesh.data(),faces.data(),n); snapshot(wide);
    snapshot(moved);
    if (moved.bvh.IsOccluded(probe) || wide.bvh.IsOccluded(probe)) std::abort();
}
int main() {
    check<4,float,uint32_t,bvhvec4>();
    check<8,float,uint32_t,bvhvec4>();
    check<4,double,uint64_t,bvhdbl3>();
    check<8,double,uint64_t,bvhdbl3>();
}
