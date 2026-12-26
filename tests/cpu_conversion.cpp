// Standalone MBVH::ConvertForCPULayout keeps the caller's SAH model.
// Packed BVH4_CPU and BVH8_CPU wrappers supply their own pricing flag.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if(std::fwrite(&x,sizeof(x),1,stdout)!=1) std::abort();
}

// Swap sibling pairs without changing the tree. Save this exact unordered
// source so both implementations compact the same input before splitting.
template<class F,class I> struct Fixture: impl::BVH<F,I> {
    void reorder() {
        auto* nodes=this->bvhNode;
        const I last=this->usedNodes-2;
        if(last<=4 || nodes[2].isLeaf()) std::abort();
        for(I i=0;i<this->usedNodes;i++) if(i!=1 && !nodes[i].isLeaf()) {
            auto& link=nodes[i].leftFirst;
            if(link==2) link=last;
            else if(link==last) link=2;
        }
        std::swap(nodes[2],nodes[last]);
        std::swap(nodes[3],nodes[last+1]);
        this->orderedNodes=false;
    }
};

template<int M,class F,class I,class V> void run(const char* path) {
    for(int shape=0;shape<4;shape++) {
        const I n=shape==0 ? 2 : shape==1 ? 13 : 67;
        std::vector<V> mesh(3*n);
        for(I i=0;i<n;i++) for(I k=0;k<3;k++) {
            const F x=shape==0 ? F(i)/2 : shape==1 ? F(0) : F(i/7);
            auto& p=mesh[3*i+k];
            p.x=x+F(k==1); p.y=F(k==2); p.z=0;
            if constexpr(sizeof(F)==4) p.w=0;
        }
        for(bool quads:{false,true}) for(bool weighted:{false,true}) for(bool probabilities:{false,true}) {
            Fixture<F,I> source;
            source.settings.enableThreading=false;
            source.BuildQuick(mesh.data(),n);
            if(shape==3) {
                source.reorder();
                if(!source.Save(path,true)) std::abort();
            }
            impl::MBVH<M,F,I> wide;
            wide.bvh=std::move(source);
            wide.settings.enableThreading=false;
            wide.leafPrimLimit=19;
            wide.lQuads=quads;
            if(weighted) {wide.c_trav=2.25f; wide.c_int=0.75f;}
            std::vector<F> weights(n*2);
            for(I i=0;i<weights.size();i++) weights[i]=F(1+i%13)/16;
            if(probabilities) wide.nodeProb=weights.data();
            wide.ConvertForCPULayout();
            if(wide.leafPrimLimit!=4 || wide.lQuads!=quads || !wide.bvh.hasOrderedNodes()) std::abort();
            if(!shape && !weighted && !probabilities && wide.mbvhNode[0].childCount!=(quads ? 1 : 2)) std::abort();
            emit(wide.mbvhNode[0].childCount);
            emit(wide.bvh.usedNodes);
            for(I i=0;i<wide.bvh.usedNodes;i++) if(i!=1) {
                const auto& p=wide.bvh.bvhNode[i];
                for(int k=0;k<3;k++) emit(p.aabbMin[k]);
                for(int k=0;k<3;k++) emit(p.aabbMax[k]);
                emit(p.leftFirst); emit(p.triCount);
            }
            for(I i=0;i<n;i++) emit(wide.bvh.primIdx[i]);
            emit(wide.usedNodes);
            emit(wide.SAHCost(0));
            for(I i=0;i<wide.usedNodes;i++) {
                const auto& p=wide.mbvhNode[i];
                for(int k=0;k<3;k++) emit(p.aabbMin[k]);
                for(int k=0;k<3;k++) emit(p.aabbMax[k]);
                emit(p.firstTri); emit(p.triCount);
                for(auto child:p.child) emit(child);
                emit(p.childCount);
            }
        }
    }
}
int main(int,char** argv) {
    run<4,float,uint32_t,bvhvec4>(argv[1]);
    run<8,float,uint32_t,bvhvec4>(argv[1]);
    run<4,double,uint64_t,bvhdbl3>(argv[2]);
    run<8,double,uint64_t,bvhdbl3>(argv[2]);
}
