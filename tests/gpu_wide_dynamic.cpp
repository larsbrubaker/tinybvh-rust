#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

template<class T> void emit(const T& v) {
    if (fwrite(&v,sizeof(v),1,stdout)!=1) abort();
}
template<class Tree, int M> void test() {
    for (unsigned mode=0; mode<8; ++mode) for (unsigned n : {1, 257, 2048}) {
        bool indexed = mode & 1, strided = mode & 2, hq = mode & 4;
        unsigned step = strided ? 2 : 1;
        std::vector<bvhvec4> vertices(n*3*step);
        std::vector<unsigned> ids(n*3);
        auto file=fopen("cpp-reference/testdata/suzanne.bin","rb");
        unsigned count;
        if (!file || fread(&count,4,1,file)!=1 || count<n) abort();
        uint32_t seed=321;
        auto rnd=[&](){seed=seed*1664525+1013904223; return float(seed>>16)/65536;};
        for(unsigned j=0;j<n*3;j++) {
            auto& v=vertices[j*step];
            if(fread(&v,16,1,file)!=1) abort();
            if(n==257) { v.x=rnd(); v.y=rnd(); v.z=rnd(); }
            v.w=strided ? float(j%13) : 0;
            emit(v);
            ids[j]=(j+1)%(3*n);
        }
        fclose(file);
        Tree t;
        t.c_trav=1.25f; t.c_int=.875f;
        t.settings.enableThreading=false;
        t.settings.useSIMDifavailable=false;
        typename Tree::Slice slice(vertices.data(),n*3,step*16);
        if (hq) {
            if (indexed && strided) t.BuildHQ(slice,ids.data(),n);
            else if(strided) t.BuildHQ(slice);
            else if(indexed) t.BuildHQ(vertices.data(),ids.data(),n);
            else t.BuildHQ(vertices.data(),n);
        } else {
            if (indexed && strided) t.Build(slice,ids.data(),n);
            else if(strided) t.Build(slice);
            else if(indexed) t.Build(vertices.data(),ids.data(),n);
            else t.Build(vertices.data(),n);
        }
        auto snapshot=[&](const auto& wide, const auto* blocks){
            emit(wide.usedNodes);
            for(unsigned i=0;i<wide.usedNodes;i++) emit(t.SAHCost(i));
            emit(wide.bvh.idxCount);
            for(unsigned i=0;i<wide.bvh.idxCount;i++) emit(wide.bvh.primIdx[i]);
            emit(t.allocatedBlocks);
            emit(t.usedBlocks);
            for(unsigned i=0;i<t.usedBlocks;i++) emit(blocks[i]);
        };
        std::vector<uint32_t> maps(n*2);
        t.SetOpacityMicroMaps(maps.data(), 7);
        for(int stage=0;stage<(n==1?1:3);stage++) {
            if(stage==2) t.SetOpacityMicroMaps(nullptr, 0);
            if(stage) t.Optimize(3-stage,4-stage);
            emit(t.opmapN);
            if constexpr(M==4) snapshot(t.bvh4,t.bvh4Data);
            else snapshot(t.bvh8,t.bvh8Data);
        }
    }
}
int main(){
    test<BVH4_GPU,4>();
    test<BVH4_AMD_HW,4>();
    test<CWBVH8_AMD_HW,8>();
}
