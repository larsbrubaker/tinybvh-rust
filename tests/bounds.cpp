#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <vector>
#include <cstdio>
using namespace tinybvh;
template<class T> void emit(const T& value){
    if(fwrite(&value,sizeof(T),1,stdout)!=1)std::abort();
}
template<class F,class V,class B> void compare(){
    for(unsigned n:{1,2,7,50001}){
        std::vector<V> boxes(2*n);
        for(unsigned i=0;i<n;i++){
            auto& lo=boxes[2*i];
            auto& hi=boxes[2*i+1];
            lo.x=F(i%97);lo.y=F(i%59);lo.z=F(i%41);
            hi.x=lo.x+F(i%3);hi.y=lo.y+F(i%5);hi.z=lo.z+F(i%7);
        }
        B tree;
        tree.settings.enableThreading=false;
        tree.BuildAABB(boxes.data(),n);
        emit(tree.usedNodes);
        for(unsigned i=0;i<tree.usedNodes;i++)if(i!=1){
            auto& node=tree.bvhNode[i];
            for(int k=0;k<3;k++)emit(node.aabbMin[k]);
            emit(node.leftFirst);
            for(int k=0;k<3;k++)emit(node.aabbMax[k]);
            emit(node.triCount);
        }
        for(unsigned i=0;i<n;i++)emit(tree.primIdx[i]);
        if constexpr(sizeof(F)==4){
            BVH_GPU gpu;
            gpu.settings.enableThreading=false;
            gpu.BuildAABB(boxes.data(),n);
            emit(gpu.usedNodes);
            for(unsigned i=0;i<gpu.usedNodes;i++)emit(gpu.bvhNode[i]);
        }
    }
}
int main(){
    compare<float,bvhvec4,BVH>();
    compare<double,bvhdbl3,BVH_Double>();
}
