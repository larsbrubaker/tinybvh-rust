// MBVH::Build reuses its own binary pool only while the BVH2 still owns
// both fragments and primitive indices. Never rebuild through an alias.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
using namespace tinybvh;

template<int M,class F,class I,class V> void run(const char* path) {
    using Wide=impl::MBVH<M,F,I>;
    std::vector<V> v(3*257);
    auto data=std::fopen("cpp-reference/testdata/bunny.bin","rb");
    if (!data || std::fseek(data,4,SEEK_SET)) std::abort();
    for (auto& p:v) {
        float xyz[4];
        if (std::fread(xyz,4,4,data)!=4) std::abort();
        p.x=xyz[0]; p.y=xyz[1]; p.z=xyz[2];
    }
    std::fclose(data);
    std::vector<I> faces(v.size());
    for (I i=0; i<v.size(); ++i) faces[i]=i;
    for (bool minimize:{false,true}) {
        auto config=[&](auto& t) {
            t.settings.enableThreading=false;
            t.settings.useSIMDifavailable=false;
            t.settings.minimizeMemUse=minimize;
        };
        auto dump=[&](Wide& w) {
            auto& b=w.bvh;
            Wide extra;
            config(extra);
            if (b.usedNodes) extra.ConvertFrom(b,false);
            I counts[]={w.usedNodes,w.allocatedNodes,b.usedNodes,b.allocatedNodes,
                extra.usedNodes,extra.allocatedNodes,b.idxCount};
            if (std::fwrite(counts,sizeof(counts),1,stdout)!=1) std::abort();
        };
        Wide owned;
        config(owned);
        owned.Build(v.data(),127); dump(owned);
        owned.Build(v.data(),faces.data(),7); dump(owned);
        owned.Build(v.data(),257); dump(owned);
        owned.BuildHQ(v.data(),17); dump(owned);
        Wide moved(std::move(owned));
        dump(owned);
        owned.Build(v.data(),1); dump(owned);
        moved.Build(v.data(),37); dump(moved);
        Wide alias;
        alias.ReferenceFrom(moved); dump(alias);
        alias.DropReference({}); dump(alias);
        config(alias);
        alias.Build(v.data(),3); dump(alias);
        impl::BVH<F,I> binary;
        config(binary);
        binary.Build(v.data(),127);
        Wide external;
        config(external);
        external.ConvertFrom(binary); dump(external);
        external.Build(v.data(),5); dump(external);
        external.Build(v.data(),1); dump(external);
        if (!binary.Save(path,true)) std::abort();
        Wide loaded=Wide::Load(path);
        dump(loaded);
        loaded.Build(v.data(),11); dump(loaded);
        loaded.Build(v.data(),3); dump(loaded);
        impl::BVH_Verbose<F,I> verbose;
        verbose.ConvertFrom(binary);
        // Round-trip into a configured receiver before testing a fresh one.
        Wide retained;
        config(retained);
        config(retained.bvh);
        retained.bvh.Build(v.data(),127);
        impl::BVH_Verbose<F,I> edited;
        edited.ConvertFrom(retained.bvh);
        retained.bvh.ConvertFrom(edited);
        retained.ConvertFrom(retained.bvh); dump(retained);
        Wide fresh;
        fresh.bvh.ConvertFrom(verbose);
        fresh.ConvertFrom(fresh.bvh); dump(fresh);
        config(fresh);
        fresh.Build(v.data(),7); dump(fresh);
        uint32_t seed=175;
        for (int i=0;i<16;++i) {
            seed=1664525*seed+1013904223;
            const I count=1+(seed>>16)%257;
            typename Wide::Slice slice(v.data(),count*3,sizeof(V));
            fresh.Build(slice); dump(fresh);
        }
    }
}
int main(int argc,char** argv) {
    if (argc!=2) return 1;
    run<4,float,uint32_t,bvhvec4>(argv[1]);
    run<8,float,uint32_t,bvhvec4>(argv[1]);
    run<4,double,uint64_t,bvhdbl3>(argv[1]);
    run<8,double,uint64_t,bvhdbl3>(argv[1]);
}
