#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;
template<class T> void emit(T v){if(fwrite(&v,sizeof(T),1,stdout)!=1)std::abort();}
template<class F,class I,class B,class V> void check(){
    for(bool indexed:{true,false}){
        V v[6]{};
        v[1].x=v[2].y=1;
        v[3].x=v[5].x=2;v[4].x=3;v[5].y=1;
        I faces[6]={0,1,2,3,4,5};
        B tree;
        tree.settings.useSIMDifavailable=false;
        if(indexed)tree.Build(v,faces,2);
        else tree.BuildHQ(v,2);
        impl::BVH_Verbose<F,I> w;
        w.ConvertFrom(tree);
        tinybvh_set_fatal_error_handler([](const char*){ throw 1; });
        for(bool skip:{false,true}){
            uint8_t accepted=1;
            try{w.Refit(0,skip);}
            catch(int){accepted=0;}
            emit(accepted);
        }
        tinybvh_set_fatal_error_handler(nullptr);
    }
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
        impl::BVH_Verbose<F,I> w;
        w.settings.enableThreading=false;
        w.ConvertFrom(tree);
        w.SplitLeafs(1);
        w.Optimize(3,2,F(0.1));
        auto bounds=[&](){
            emit(w.usedNodes);
            for(I i=0;i<w.usedNodes;i++){
                auto& a=w.bvhNode[i];
                for(int k=0;k<3;k++)emit(a.aabbMin[k]);
                for(int k=0;k<3;k++)emit(a.aabbMax[k]);
                emit(a.left);emit(a.right);emit(a.triCount);emit(a.firstTri);emit(a.parent);
            }
            for(I i=0;i<n;i++)emit(w.primIdx[i]);
        };
        auto original=v;
        for(I i=0;i<3*n;i++){
            v[i].z=i%3==1 ? F(-0.0) : F(0.0);
            v[i].x-=F(i%23)/8;
        }
        w.Refit(0,false);bounds();
        w.Refit(0,true);bounds();
        std::copy(original.begin(),original.end(),v.begin());
        w.Refit(0,false);bounds();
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
