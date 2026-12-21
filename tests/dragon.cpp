// Compile the original grid and TLAS loops without the window or TinyOCL.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#define INST_IDX_BITS 12
#include "tiny_bvh.h"
#include <fstream>
#include <vector>
#include <cstdio>
using namespace tinybvh;
#include "scene.inc"
namespace kernel {
using float3 = bvhvec3;
using float4 = bvhvec4;
using uint = uint32_t;
using std::isnan;
using std::fmin;
using std::fmax;
static float3 fmin(float3 a,float3 b){return tinybvh_min(a,b);}
static float3 fmax(float3 a,float3 b){return tinybvh_max(a,b);}
struct Node { float4 lmin,lmax,rmin,rmax; };
std::vector<Node> tlasNodes;
uint* tlasIdx;
auto instances = instance;
const float4 *bistroNodes=nullptr,*bistroTris=nullptr,*dragonNodes=nullptr,*dragonTris=nullptr;
static float4 traverse_cwbvh(const float4*,const float4*,float3 o,float3 d,float3,float t){
    Ray r(o,d,t);
    dragon.Intersect(r);
    return float4(r.hit.t,r.hit.u,r.hit.v,tinybvh_as_float(r.hit.prim));
}
static bool isoccluded_cwbvh(const float4*,const float4*,float3 o,float3 d,float3,float t){
    return dragon.IsOccluded(Ray(o,d,t));
}
#define STACK_SIZE 32
#define DEPRECATED_TLAS_PATH
#define global
#define TransformPoint tinybvh_transform_point
#define TransformVector tinybvh_transform_vector
#define as_float tinybvh_as_float
#define as_uint tinybvh_as_uint
#include "tlas.inc"
#undef as_uint
#undef as_float
#undef global
}
template<class T> void emit(const T* p,size_t n=1){
    if (fwrite(p,sizeof(T),n,stdout)!=n) std::abort();
}
struct Probe { bvhvec4 o,d,inv; };
#ifdef DRAGON_OPENCL
#include "dragon_opencl.h"
#endif
int main(int argc, char** argv){
#ifdef DRAGON_OPENCL
    if(argc==2){
        if(!strncmp(argv[1],"extend",6)){
            dragon.settings.enableThreading=tlas.settings.enableThreading=false;
            build();
        }
        return device({},argv[1]);
    }
#endif
    if(!std::ifstream("testdata/dragon.bin"))return 2;
    dragon.settings.enableThreading=tlas.settings.enableThreading=false;
    build();
    static_assert(sizeof(BLASInstance)==192 && offsetof(BLASInstance,mask)==156);
    kernel::tlasNodes.resize(tlas.usedNodes);
    memcpy(kernel::tlasNodes.data(),tlas.bvhNode,64*tlas.usedNodes);
    kernel::tlasIdx=tlas.bvh.primIdx;
    std::vector<Probe> rays;
    auto add=[&](bvhvec3 o,bvhvec3 d,float limit){
        rays.push_back({bvhvec4(o,1),bvhvec4(d,limit),bvhvec4(tinybvh_rcp(d),1)});
    };
    // Probe every instance, including those whose IDs wrap at eight bits.
    for(int i=0;i<DRAGONS;i++){
        const auto& m=instance[i].transform;
        add({m[3]+.01f,m[7]+.03f,m[11]-.41f},{.07f,-.04f,1.f},i%2?.4f:.7f);
    }
    for(int y=0;y<90;y++) for(int x=0;x<160;x++){
        float u=(x+.5f)/160-.5f, v=(y+.5f)/90-.5f;
        add({7,7,-8},{u*2,-v*1.125f,1},8.f+float(x%16));
    }
#ifdef DRAGON_OPENCL
    return device(rays);
#endif
    fprintf(stderr,"dragon %u nodes %u triangle blocks, TLAS %u nodes\n",dragon.usedBlocks/5,dragon.usedTriBlocks,tlas.usedNodes);
    if(argc==1){
        emit(&dragon.usedBlocks);emit(dragon.bvh8Data,dragon.usedBlocks);
        emit(&dragon.usedTriBlocks);emit(dragon.bvh8Tris,dragon.usedTriBlocks);
        emit(&tlas.usedNodes);emit(tlas.bvhNode,tlas.usedNodes);
        emit(tlas.bvh.primIdx,DRAGONS);
        for(int i=0;i<DRAGONS;i++)emit(reinterpret_cast<const unsigned char*>(&instance[i]),160);
    }
    size_t hits=0, blocked=0;
    for(const auto& r:rays){
        auto h=kernel::traverse_tlas(r.o,r.d,r.inv,BVH_FAR,nullptr);
        uint32_t shadow=kernel::isoccluded_tlas(r.o,r.d,r.inv,r.d.w);
        emit(&h);emit(&shadow);
        hits+=h.x<BVH_FAR;blocked+=shadow;
    }
    fprintf(stderr,"%zu hits, %zu shadow hits in %zu rays\n",hits,blocked,rays.size());
}
