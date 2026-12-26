// Exercise the persistent BVHBase::lQuads switch on the binary SBVH.
#define MAXHQBINS 257
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T v) {
    if (std::fwrite(&v,sizeof(v),1,stdout)!=1) std::abort();
}

template<class F, class I, class V> void check() {
    using B = impl::BVH<F,I>;
    std::vector<V> vertices(3*50000);
    uint32_t seed = 0x27182818;
    auto sample = [&] {
        seed = seed * 1664525u + 1013904223u;
        return F(seed >> 20) / F(1024);
    };
    for (unsigned i=0;i<vertices.size();++i) {
        V& p=vertices[i];
        if (i<6) {
            p.x=F(i/3)*F(1.25)+F(i%3==1);
            p.y=F(i%3==2); p.z=0;
        } else if (i<3*513) {
            p.x=sample(); p.y=sample(); p.z=sample();
        } else {
            p.x=F(i/3%223)+F(i%3==1)*F(.5);
            p.y=F(i/3/223)+F(i%3==2)*F(.5); p.z=0;
        }
    }
    struct Record { V vertex; F pad[8-sizeof(V)/sizeof(F)]; };
    static_assert(sizeof(Record)==8*sizeof(F));
    std::vector<Record> records;
    for (auto v : vertices) records.push_back({v,{F(1337),F(-9),F(10),F(20)}});
    std::vector<I> indices(513*3);
    for (bool quads : {true,false}) {
        char path[32];
        std::snprintf(path,sizeof(path),"seed%zu-%d",sizeof(I),int(quads));
        B src;
        src.settings.useSIMDifavailable=false;
        src.settings.enableThreading=false;
        src.BuildQuick(vertices.data(),2);
        src.lQuads=quads;
        if (!src.Save(path,true)) std::abort();
        B tree;
        if (!tree.Load(path,typename B::Slice{})) std::abort();
        for (I n : {2,3,4,5,7,8,9,12,17,37,128,513,50000}) {
            tree.settings.enableThreading=n==50000;
            tree.hqbvhbins=n==37?129:8;
            tree.hqbvhoddeven=n==128;
            tree.settings.keepSplitting=n==17;
            if (n==5) tree.BuildQuick(vertices.data(),n);
            if (n==12) tree.Build(vertices.data(),n);
            if (n==37 || n==513) {
                for (I i=0;i<3*n;++i) indices[i]=3*n-1-i;
            }
            if (n==37) tree.BuildHQ(vertices.data(),indices.data(),n);
            else if (n==128 || n==513) {
                typename B::Slice slice(&records[0].vertex,3*n,sizeof(Record));
                if (n==128) tree.BuildHQ(slice);
                else tree.BuildHQ(slice,indices.data(),n);
            } else tree.BuildHQ(vertices.data(),n);
            emit(tree.usedNodes); emit(I(tree.lQuads)); emit(tree.SAHCost());
            for (I i=0;i<tree.usedNodes;++i) if (i!=1) {
                auto& b=tree.bvhNode[i];
                for(int k=0;k<3;++k) emit(F(b.aabbMin[k]));
                emit(b.leftFirst);
                for(int k=0;k<3;++k) emit(F(b.aabbMax[k]));
                emit(b.triCount);
            }
            emit(tree.idxCount);
            for (I i=0;i<tree.idxCount;++i) emit(tree.primIdx[i]);
        }
    }
}
int main() {
    check<float,uint32_t,bvhvec4>();
    check<double,uint64_t,bvhdbl3>();
}
