// A null BLAS list skips Update. Never traverse the resulting C++ TLAS.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T value) {
    if (fwrite(&value, sizeof value, 1, stdout) != 1) std::abort();
}

template<class F, class I> void compare() {
    using Inst = impl::BLASInstance<F,I>;
    using B = impl::BVH<F,I>;
    using Base = impl::BVHBase<F,I>;
    using V = typename Inst::Vec3;
    for (unsigned mode : {0,1,2}) for (unsigned n : {1,2,17,4099}) {
        std::vector<Inst> items(n);
        for (unsigned i=0;i<n;i++) {
            auto& v=items[i];
            F x=F(i%29), y=F(i%11), z=F(i%5);
            v.transform[3]=x; v.transform[7]=y; v.transform[11]=z;
            v.invTransform[3]=-x; v.invTransform[7]=-y; v.invTransform[11]=-z;
            v.invTransform[1]=-F(0);
            v.aabbMin=V(x-F(i%3),y-F(0.5),z-F(0.25));
            v.aabbMax=V(x+F(2)+F(0x1p-38),y+F(1),z+F(1));
            v.mask=0x80000001u+i;
            v.blasIdx=i%3;
        }
        B tree;
        tree.settings.enableThreading=false;
        if (mode) {
            tree.c_int=0.75f;
            tree.c_trav=3.25f;
            tree.settings.keepSplitting=mode==2;
        }
        if (mode==1) tree.Build(items.data(),n,static_cast<B**>(nullptr),0);
        else tree.Build(items.data(),n,static_cast<Base**>(nullptr),0);
        for (bool f : {tree.isTLAS(),tree.isBLAS(),tree.isIndexed(),tree.hasCustomGeom(),
                       tree.isOverAABBs(),tree.isOverIndices(),tree.isRefittable(),
                       tree.isRebuildable(),tree.mayHaveHoles(),tree.hasOrderedNodes(),
                       tree.hasOpacityMicroMaps()}) emit(uint8_t(f));
        emit(tree.SAHCost());
        emit(tree.Depth());
        emit(tree.NodeCount()); emit(tree.LeafCount()); emit(tree.PrimCount());
        emit(tree.usedNodes); emit(tree.idxCount);
        for (I i=0;i<tree.usedNodes;i++) {
            const auto& node=tree.bvhNode[i];
            for (int k=0;k<3;k++) emit(node.aabbMin[k]);
            emit(node.leftFirst);
            for (int k=0;k<3;k++) emit(node.aabbMax[k]);
            emit(node.triCount);
        }
        for (I i=0;i<tree.idxCount;i++) emit(tree.primIdx[i]);
        for (const auto& item : items)
            if (fwrite(&item,39*sizeof(F)+4,1,stdout)!=1) std::abort();
    }
}

int main() {
    compare<double,uint64_t>();
    compare<float,uint32_t>();
}
