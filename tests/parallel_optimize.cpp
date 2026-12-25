// Use serial BuildQuick to isolate threaded reinsertion and refit from
// schedule-dependent node numbering during the original construction.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;
template<class T> void emit(T value) {
    if(std::fwrite(&value,sizeof(T),1,stdout)!=1) std::abort();
}
template<class F,class I,class V> void run(bool sparse) {
    constexpr I n=65537;
    std::vector<V> mesh(3*n);
    uint32_t seed=289;
    auto sample=[&](){
        seed=1664525u*seed+1013904223u;
        return F(seed>>16)/65536;
    };
    for(I i=0;i<n;i++) {
        const F x=F(i%257)+sample(), y=F(i/257)+sample(), z=F(i%13)+sample();
        for(I j=0;j<3;j++) {
            auto& v=mesh[i*3+j];
            v.x=x+sample(); v.y=y+sample(); v.z=z+sample();
        }
    }
    impl::BVH<F,I> source;
    source.settings.enableThreading=false;
    source.BuildQuick(mesh.data(),n);
    impl::BVH_Verbose<F,I> tree;
    tree.ConvertFrom(source);
    tree.settings.enableThreading=true;
    // A large epsilon guarantees sparse stride reduction on successive passes.
    if(sparse) tree.Optimize(5,4,F(1000000));
    else tree.Optimize(3,1,F(0));
    emit(tree.usedNodes);
    for(I i=0;i<tree.usedNodes;i++){
        const auto& node=tree.bvhNode[i];
        for(int k=0;k<3;k++) emit(node.aabbMin[k]);
        for(int k=0;k<3;k++) emit(node.aabbMax[k]);
        emit(node.left); emit(node.right); emit(node.triCount);
        emit(node.firstTri); emit(node.parent);
    }
    for(I i=0;i<n;i++) emit(tree.primIdx[i]);
    // The two final passes of BVH::Optimize visit leaves left first.
    tree.SortIndices();
    source.ConvertFrom(tree);
    emit(source.usedNodes);
    for(I i=0;i<source.usedNodes;i++) if(i!=1) {
        const auto& node=source.bvhNode[i];
        for(int k=0;k<3;k++) emit(node.aabbMin[k]);
        emit(node.leftFirst);
        for(int k=0;k<3;k++) emit(node.aabbMax[k]);
        emit(node.triCount);
    }
    for(I i=0;i<n;i++) emit(source.primIdx[i]);
}
int main(int, char** argv){
    bool sparse=argv[2][0]=='1';
    if(argv[1][0]=='4') run<float,uint32_t,bvhvec4>(sparse);
    else run<double,uint64_t,bvhdbl3>(sparse);
}
