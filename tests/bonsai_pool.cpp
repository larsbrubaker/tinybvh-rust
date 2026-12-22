#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

int main() {
    for (uint32_t n : {1, 2, 17, 128, 257, 4097}) {
        std::vector<bvhvec4> v(3*n);
        uint32_t seed=77;
        for (auto& vertex : v) {
            for (int k=0;k<3;k++) {
                seed=1664525*seed+1013904223;
                vertex[k]=float(seed>>16)/65536;
            }
        }
        if (n==257) {
            auto file=fopen("cpp-reference/testdata/bunny.bin","rb");
            if (!file || fseek(file,4,SEEK_SET) ||
                fread(v.data(),16,v.size(),file)!=v.size()) return 1;
            fclose(file);
        }
        for (int mode=0;mode<6;mode++) {
            BVH b;
            b.settings.enableThreading=false;
            b.settings.useSpatialSplits=mode==1 || mode==3 || mode==5;
            b.settings.usePresplitting=mode==2 || mode==3 || mode==4;
            b.settings.presplitFactor=0.375f;
            b.settings.binnedBVH=mode>=4;
            b.Build(v.data(),n);
            impl::MBVH<4,float,uint32_t> wide;
            wide.settings.enableThreading=false;
            wide.ConvertFrom(b,false);
            uint32_t words[]={b.allocatedNodes,b.usedNodes,b.idxCount,wide.allocatedNodes};
            if (fwrite(words,sizeof(words),1,stdout)!=1) return 1;
        }
    }

    // Three fifths of these triangles cross x=0. A fresh HQ build lacks
    // enough fragment slots to clip all of them. Reuse changes the split.
    std::vector<bvhvec4> data(3*2048);
    for (uint32_t i=0;i<2048;i++) {
        const float side=i%2 ? 1.0f : -1.0f;
        const float x=side*(i%5<3 ? 0.5f : 8.0f), r=i%5<3 ? 10.5f : 1.0f;
        data[3*i]=bvhvec4(x-r,0,0,0);
        data[3*i+1]=bvhvec4(x+r,0,0,0);
        data[3*i+2]=bvhvec4(x,1,0,0);
    }
    for (bool reuse : {false,true}) {
        impl::MBVH<4,float,uint32_t> slot;
        slot.settings.enableThreading=false;
        if (reuse) slot.Build(data.data(),2048);
        slot.settings.useSpatialSplits=true;
        slot.Build(data.data(),1025);
        auto& b=slot.bvh;
        uint32_t words[]={b.allocatedNodes,b.usedNodes,b.idxCount,slot.usedNodes};
        if (fwrite(words,sizeof(words),1,stdout)!=1) return 1;
        if (fwrite(b.primIdx,4,b.idxCount,stdout)!=b.idxCount) return 1;
    }
}
