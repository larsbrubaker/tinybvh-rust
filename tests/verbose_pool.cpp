#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>

template<class T> void emit(T value) {
    if (std::fwrite(&value,sizeof(T),1,stdout)!=1) std::abort();
}

template<class F,class I> void compare() {
    using Binary=tinybvh::impl::BVH<F,I>;
    using Verbose=tinybvh::impl::BVH_Verbose<F,I>;
    for (I n : {1,17,37,127}) {
        std::vector<typename Binary::Vertex> v(3*n);
        unsigned seed=47;
        for (I i=0;i<3*n;++i) {
            seed=1664525*seed+1013904223;
            v[i].x=F(i%3==1)+(n==37 ? F(i/12)*4 : F(0));
            v[i].y=F(i%3==2);
            v[i].z=n==37 ? F(seed>>24)/4096 : F(0);
        }
        if (n==127) {
            FILE* file=std::fopen("cpp-reference/testdata/bunny.bin","rb");
            if (!file || std::fseek(file,4,SEEK_SET)) std::abort();
            for (auto& p : v) {
                float coords[4];
                if (std::fread(coords,4,4,file)!=4) std::abort();
                p.x=coords[0]; p.y=coords[1]; p.z=coords[2];
            }
            std::fclose(file);
        }
        Binary source;
        source.settings.enableThreading=false;
        if (n==127) source.BuildHQ(v.data(),n);
        else source.Build(v.data(),n);
        Verbose verbose;
        verbose.settings.enableThreading=false;
        verbose.ConvertFrom(source);
        auto snapshot=[&]{
            emit(verbose.usedNodes); emit(verbose.allocatedNodes);
            emit(I(verbose.mayHaveHoles()));
            for (bool compact : {true,false}) {
                Binary dest;
                dest.ConvertFrom(verbose,compact);
                emit(dest.usedNodes); emit(dest.allocatedNodes);
                tinybvh::impl::MBVH<4,F,I> wide;
                wide.ConvertFrom(dest,false);
                emit(wide.allocatedNodes);
                for (I i=0;i<dest.usedNodes;++i) if (i!=1) {
                    const auto& node=dest.bvhNode[i];
                    for (int k=0;k<3;++k) emit(node.aabbMin[k]);
                    for (int k=0;k<3;++k) emit(node.aabbMax[k]);
                    emit(node.leftFirst); emit(node.triCount);
                }
            }
        };
        snapshot();
        if (n!=127) {
            verbose.SplitLeafs(1);
            snapshot();
            verbose.mergeLeafCap=4;
            verbose.MergeLeafs();
            snapshot();
        }
        verbose.Optimize(0,8);
        snapshot();
        verbose.Compact();
        snapshot();
        verbose.Optimize(1,8);
        snapshot();
        source.ConvertFrom(verbose);
        emit(source.allocatedNodes);
        source.Optimize(1,8);
        emit(source.allocatedNodes);
    }
}

int main() {
    compare<float,uint32_t>();
    compare<double,uint64_t>();
}
