#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <vector>
#include <cstdio>
using namespace tinybvh;
template<class T> void emit(T v){ if(fwrite(&v,sizeof(v),1,stdout)!=1) std::abort(); }
template<int M,class F,class I,class B,class V>
void compare(){
    for(I n:{1,3,37,32768}){
        std::vector<V> vertices(n*3);
        uint32_t seed=47;
        auto rnd=[&](){seed=1664525*seed+1013904223;return F(seed>>16)/65536;};
        for(I i=0;i<n;i++){
            const F x=rnd(),y=rnd(),z=rnd();
            for(int k=0;k<3;k++){
                V& v=vertices[i*3+k];v.x=x+rnd()/4;v.y=y+rnd()/4;v.z=z+rnd()/4;
            }
        }
        B b;b.settings.enableThreading=false;
        std::vector<I> idx(n*3);
        for(I i=0;i<3*n;i++)idx[i]=3*n-1-i;
        if(n==37)b.Build(vertices.data(),idx.data(),n);
        else b.Build(vertices.data(),n);
        for(I limit:{0,2,3,4}){
            tinybvh::impl::MBVH<M,F,I> w;
            w.settings.enableThreading=false;
            std::vector<F> probabilities(b.usedNodes);
            if(limit==2){
                for(I i=0;i<b.usedNodes;i++)probabilities[i]=F(1+(i%16))/16;
                w.nodeProb=probabilities.data();
            }
            if(limit==3){b.SplitLeafs(4);w.lQuads=true;}
            w.leafPrimLimit=limit==3?4:limit;
            w.ConvertFrom(b);
            if(limit==4){
                for(auto& v:vertices)v.y=v.x-v.y*2;
                w.Refit();
            }
            std::vector<uint32_t> blocks(w.usedNodes),base(w.usedNodes);
            std::vector<I> order(w.usedNodes);
            I count=w.BlockLayout(M/2,3,blocks.data(),base.data(),order.data());
            emit(count);
            for(I i=0;i<count;i++){auto id=order[i];emit(id);emit(blocks[id]);emit(base[id]);}
            emit(w.usedNodes);emit(w.LeafCount());emit(w.SAHCost());
            emit(w.LeafCount(1));emit(w.SAHCost(1));
            for(I i=0;i<w.usedNodes;i++){
                auto& a=w.mbvhNode[i];
                for(int k=0;k<3;k++)emit(a.aabbMin[k]);
                emit(a.firstTri);
                for(int k=0;k<3;k++)emit(a.aabbMax[k]);
                emit(a.triCount);
                for(auto j:a.child)emit(j);
                emit(a.childCount);
            }
        }
    }
}
int main(){
    compare<4,float,uint32_t,BVH,bvhvec4>();
    compare<8,float,uint32_t,BVH,bvhvec4>();
    compare<4,double,uint64_t,BVH_Double,bvhdbl3>();
    compare<8,double,uint64_t,BVH_Double,bvhdbl3>();
}
