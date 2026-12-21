// Exercise the four public pass-3 operations independently of ConvertFrom's
// cost planner. The two interspersed sentinel entries represent emitted leaves.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;
template<class T> void emit(T value) {
    if (std::fwrite(&value,sizeof(value),1,stdout)!=1) std::abort();
}
template<int M,class F,class I,class V> void run() {
    constexpr I n=67, capacity=11+4*M, none=I(-1);
    std::vector<V> v(3*n);
    for(I i=0;i<n;i++) for(I k=0;k<3;k++) {
        auto& p=v[3*i+k];
        p.x=F(i*2)+F(k==1); p.y=F(k==2); p.z=F(i%3)/8;
    }
    impl::BVH<F,I> b;
    b.settings.enableThreading=false;
    b.BuildQuick(v.data(),n);
    std::vector<I> subFirst(b.usedNodes),subCount(b.usedNodes);
    for(I i=b.usedNodes;i-->0;) if(i!=1) {
        const auto& p=b.bvhNode[i];
        if(p.isLeaf()) {
            subFirst[i]=p.leftFirst;
            subCount[i]=p.triCount;
        } else {
            const I l=p.leftFirst;
            subFirst[i]=std::min(subFirst[l],subFirst[l+1]);
            subCount[i]=subCount[l]+subCount[l+1];
        }
    }
    using W=impl::MBVH<M,F,I>;
    W wide;
    for(unsigned mode=0;mode<11;mode++) for(bool merge:{false,true}) {
        uint32_t seed=314159+mode;
        std::vector<uint8_t> dist(b.usedNodes*M,255), flags(b.usedNodes,3);
        for(I i=0;i<b.usedNodes;i++) if(i!=1) {
            if(b.bvhNode[i].isLeaf() || (merge && subCount[i]<=8 && i%2==0)) flags[i]|=4;
            if(b.bvhNode[i].isLeaf()) continue;
            for(unsigned s=2;s<=M;s++) {
                unsigned k=s/2;
                if(mode==1) k=1;
                if(mode==2) k=s<M && i%3==0 ? 0 : s-1;
                if(mode>=3) {
                    seed=1664525u*seed+1013904223u;
                    k=s<M && (seed>>30)==0 ? 0 : 1+(seed>>8)%(s-1);
                }
                dist[i*M+s-1]=k;
            }
        }
        for(I i=0;i<b.usedNodes;i++) if(i!=1) {
            I term[M];
            std::fill_n(term,M,I(7919));
            emit(wide.DecodeWalk(b,i,dist.data(),term));
            for(auto id:term) emit(id);
        }
        std::vector<typename W::MBVHNode> nodes(capacity);
        for(auto& x:nodes) {
            for(int k=0;k<3;k++) x.aabbMin[k]=F(-9), x.aabbMax[k]=F(9);
            x.firstTri=31; x.triCount=7; x.childCount=2;
            std::fill_n(x.child,M,I(99));
        }
        wide.mbvhNode=nodes.data();
        std::vector<I> src(capacity,401), first(capacity,127);
        const I l=b.bvhNode[b.bvhNode[0].leftFirst].leftFirst;
        const I r=b.bvhNode[b.bvhNode[0].leftFirst+1].leftFirst;
        src[1]=l; src[2]=none; src[3]=l+1; src[4]=r; src[5]=none; src[6]=r+1;
        auto dump=[&]() {
            for(I x:first) emit(x);
            for(I x:src) emit(x);
            for(const auto& x:nodes) {
                for(int k=0;k<3;k++) emit(x.aabbMin[k]);
                emit(x.firstTri);
                for(int k=0;k<3;k++) emit(x.aabbMax[k]);
                emit(x.triCount);
                for(auto child:x.child) emit(child);
                emit(x.childCount);
            }
        };
        wide.DecodeCount(b,1,7,dist.data(),src.data(),first.data());
        dump();
        I next=10;
        for(I i=1;i<7;i++) {
            I count=first[i];
            first[i]=next;
            next+=count;
        }
        I term[M];
        const auto count=wide.DecodeWalk(b,src[3],dist.data(),term);
        wide.DecodeEmit(b,3,term,count,first[3],flags.data(),subFirst.data(),subCount.data(),src.data());
        dump();
        auto write=[&](I begin,I end) {
            wide.DecodeWrite(b,begin,end,dist.data(),flags.data(),subFirst.data(),subCount.data(),first.data(),src.data());
            dump();
        };
        write(4,7);
        write(1,3);
        wide.mbvhNode=nullptr; // scratch storage belongs to the vector
    }
}
int main(){
    run<4,float,uint32_t,bvhvec4>();
    run<8,float,uint32_t,bvhvec4>();
    run<4,double,uint64_t,bvhdbl3>();
    run<8,double,uint64_t,bvhdbl3>();
}
