#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;
template<class T> void emit(T v){if(fwrite(&v,sizeof(T),1,stdout)!=1)std::abort();}
template<class F,class I,class B,class V> void check(){
    {
        const I n=16384;
        std::vector<V> v(n*3);
        for(I i=0;i<n;i++)for(I k=0;k<3;k++){
            auto& p=v[3*i+k];
            p.x=F(i%128)+F(k==1);p.y=F(i/128)+F(k==2);p.z=F(i%7);
        }
        B tree;
        tree.settings.useSIMDifavailable=false;
        tree.settings.enableThreading=false;
        tree.BuildQuick(v.data(),n);
        tree.settings.enableThreading=true;
        tree.Optimize(4,3,F(0.1));
        emit(tree.usedNodes);
        for(I i=0;i<tree.usedNodes;i++){
            auto& a=tree.bvhNode[i];
            for(int k=0;k<3;k++)emit(a.aabbMin[k]);
            emit(a.leftFirst);
            for(int k=0;k<3;k++)emit(a.aabbMax[k]);
            emit(a.triCount);
        }
        for(I i=0;i<n;i++)emit(tree.primIdx[i]);
    }
    for(I n:{1,7,37,2048}){
        std::vector<V> v(n*3);
        for(I i=0;i<3*n;i++){
            auto& p=v[i]; auto j=n==7?i%3:i;
            p.x=F((j*71)%199)/16;p.y=F((j*67)%223)/32;p.z=F((j*31)%109)/8;
        }
        B tree;
        tree.settings.enableThreading=false;
        tree.Build(v.data(),n);
        impl::BVH_Verbose<F,I> w;
        w.settings.enableThreading=false;
        w.ConvertFrom(tree);
        auto dump=[&](){
            emit(w.usedNodes);emit(w.NodeCount());emit(w.SAHCost());
            for(I i=0;i<w.usedNodes;i++){
                auto& a=w.bvhNode[i];
                for(int k=0;k<3;k++)emit(a.aabbMin[k]);
                emit(a.left);
                for(int k=0;k<3;k++)emit(a.aabbMax[k]);
                emit(a.right);emit(a.triCount);emit(a.firstTri);emit(a.parent);
            }
            for(I i=0;i<n;i++)emit(w.primIdx[i]);
        };
        dump();
        w.SplitLeafs(1);dump();
        w.SortIndices();dump();
        w.MergeLeafs();dump();
        w.Compact();dump();
        for(auto& p:v)p.z=p.x-p.z;
        w.Refit(0,false);dump();
        w.Optimize(1,0,F(0.1));dump();
        w.Optimize(8,3,F(0.1));dump();
        w.SortIndices();dump();
        B copy;copy.ConvertFrom(w);
        emit(copy.usedNodes);
        for(I i=0;i<copy.usedNodes;i++){
            auto& a=copy.bvhNode[i];
            for(int k=0;k<3;k++)emit(a.aabbMin[k]);
            emit(a.leftFirst);
            for(int k=0;k<3;k++)emit(a.aabbMax[k]);
            emit(a.triCount);
        }
        for(I i=0;i<n;i++)emit(copy.primIdx[i]);
    }
}
int main(){
    check<float,uint32_t,BVH,bvhvec4>();
    check<double,uint64_t,BVH_Double,bvhdbl3>();
}
