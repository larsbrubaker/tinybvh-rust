#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <fstream>
using namespace tinybvh;
struct fenster { int keys[256] = {}; };
#include "hair.inc"
namespace kernel {
using float4=bvhvec4;
using std::min;
using std::max;
#include "segments.inc"
}

template<class T> void send(const T *p, size_t n=1){
    if(fwrite(p,sizeof(T),n,stdout)!=n)std::abort();
}

#ifdef HAIR_OPENCL
#include "hair_opencl.h"
#endif
int main(int argc,char** argv){
    if(argc!=2&&argc!=3)return 1;
    LoadHair(argv[1]);
    BVH_GPU bvh;
    bvh.BuildAABB((bvhvec4*)strandBox,strandCount);
    fenster f;
    UpdateCamera(0,f);
#ifdef HAIR_OPENCL
    if(argc==3){render(bvh,argv[2]);return 0;}
#endif
    send(&strandCount);
    send(&offset);
    send(&bvh.usedNodes);
    for(auto v:{rd.eye,rd.p0,rd.p1,rd.p2})send(&v.x,3);
    send(strands,strandCount);
    send(vertPool,offset);
    for(uint32_t i=0;i<strandCount;i++){
        send(&strandBox[i].minBounds.x,3);
        send(&strandBox[i].maxBounds.x,3);
    }
    send(bvh.bvh.primIdx,strandCount);
    send(bvh.bvhNode,bvh.usedNodes);
    for(uint32_t i=0;i<strandCount;i++){
        const auto strand=strands[i];
        for(int j=0;j<kernel::rocap_segment_count(strand.N);j++){
            bvhvec4 c[4];
            kernel::rocap_segment_dc(vertPool+strand.offset,strand.N,j,c);
            send(c,4);
        }
    }
    delete[] vertPool;
    delete[] strands;
    delete[] strandBox;
}
