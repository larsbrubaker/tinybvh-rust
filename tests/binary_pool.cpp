// Reserved BVH2 slots survive edits and smaller builds only while the
// receiver still has its construction buffers (tiny_bvh_base.h:2714).
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;
template<class T> void emit(T value) {
    if (fwrite(&value,sizeof(T),1,stdout)!=1) std::abort();
}

template<class F,class I,class V> void run(const char* file) {
    using Tree=impl::BVH<F,I>;
    std::vector<V> v(257*3);
    std::vector<I> faces(v.size());
    uint32_t seed=31;
    for (size_t j=0;j<v.size();j++) {
        seed=1664525*seed+1013904223;
        v[j].x=F(j/3)+F(j%3==1)/2;
        v[j].y=F(j%3==2);
        v[j].z=F(seed>>24)/256;
        faces[j]=j;
    }
    std::vector<uint32_t> maps(257,1);
    Tree tree;
    tree.SetOpacityMicroMaps(maps.data(),1);
    auto configure=[&](){
        tree.settings.enableThreading=false;
        tree.settings.useSIMDifavailable=false;
        tree.settings.useSpatialSplits=false;
        tree.settings.usePresplitting=false;
        tree.settings.useFullSweep=false;
    };
    auto dump=[&](){
        emit(tree.allocatedNodes);emit(tree.usedNodes);emit(tree.idxCount);
        emit(uint8_t(tree.hasOpacityMicroMaps()));emit(uint8_t(tree.isOverIndices()));
        emit(uint8_t(tree.isRefittable()));emit(tree.SAHCost(0));
        for (I j=0;j<tree.idxCount;j++) emit(tree.primIdx[j]);
        for (I j=0;j<tree.usedNodes;j++) if (j!=1) {
            const auto& a=tree.bvhNode[j];
            for (int k=0;k<3;k++) emit(a.aabbMin[k]);
            for (int k=0;k<3;k++) emit(a.aabbMax[k]);
            emit(a.leftFirst);emit(a.triCount);
        }
        if (!tree.Save(file,false)) std::abort();
        FILE* f=fopen(file,"rb");
        size_t offset=uintptr_t(&tree.allocatedNodes)-uintptr_t(&tree);
        I saved=0;
        if (!f || fseek(f,4+sizeof(I)+offset,SEEK_SET) || fread(&saved,sizeof(I),1,f)!=1) std::abort();
        fclose(f);emit(saved);
    };
    configure();
    tree.Build(v.data(),I(127));dump();
    tree.Build(v.data(),faces.data(),I(17));dump();
    tree.BuildQuick(v.data(),I(1));dump();
    tree.BuildHQ(v.data(),I(257));dump();
    tree.Compact();dump();
    tree.Optimize(1,8);dump();
    configure();tree.Build(v.data(),I(37));dump();
    if (!tree.Load(file,v.data(),I(37))) std::abort();
    dump();
    configure();tree.Build(v.data(),I(17));dump();
    configure();tree.settings.usePresplitting=true;tree.settings.presplitFactor=.5f;
    tree.settings.useFullSweep=true;
    tree.Build(v.data(),I(127));dump();
    tree.Compact();dump();
    configure();tree.Build(v.data(),I(1));dump();
    struct Record {V vertex; F extra[4];};
    std::vector<Record> records(v.size());
    for (size_t i=0;i<v.size();++i) records[i].vertex=v[i];
    typename Tree::Slice slice(&records[0].vertex,3*19,sizeof(Record));
    tree.Build(slice,faces.data(),I(17));dump();
    tree.BuildQuick(slice);dump();
}

int main(int argc,char** argv) {
    if (argc!=2) return 1;
    run<float,uint32_t,bvhvec4>(argv[1]);
    run<double,uint64_t,bvhdbl3>(argv[1]);
}
