// Compile the pinned sampling and traversal sections verbatim, without
// DensityField::Sample (ambiguous size_t overload on Apple Clang).
#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <vector>
#include <algorithm>
#include <fstream>
using tinybvh::bvhvec3;
using tinybvh::bvhvec4;
static const uint32_t STACK_SIZE = TINYBVH_STACK_SIZE;
#include BVHOPT
static std::ofstream out;
template<class T> static void emit(T x) { out.write((char*)&x,sizeof(x)); }
template<int M> static void wide(tinybvh::BVH& b, const RaySet& rays, float* prob) {
    tinybvh::MBVH<M> m;
    m.nodeProb=prob;
    m.leafPrimLimit=4;
    m.lQuads=true;
    m.ConvertFrom(b,true);
    for(bool quads:{false,true}) {
        double x,y,z,w;
        CountWideSteps(m,rays,quads,x,y,z,w);
        emit(x);emit(y);emit(z);emit(w);
    }
}
int main(int argc,char** argv) {
    if(argc!=3) return 1;
    out.open(argv[2],std::ios::binary);
    std::vector<bvhvec4> mesh;
    if(!LoadMesh(argv[1],mesh)) return 2;
    tinybvh::BVH b;
    b.settings.useSIMDifavailable=false;
    b.settings.bonsaiTopTree=tinybvh::BONSAI_TOP_CHEAPEST;
    b.Build(mesh.data(),mesh.size()/3);
    emit(b.usedNodes);
    emit(TreeDepth(b));
    SampleRNG rng(1);
    bvhvec3 probe(rng.f(),rng.f(),rng.f());
    SampleRNG first(1);
    emit(uint32_t(probe.x!=first.f()));
    // FP_FAST_FMAF may still select explicit fmaf with contraction off.
    volatile float a=1.0f+0x1p-23f, c=1.0f-0x1p-23f;
    emit(uint32_t(tinybvh::tinybvh_fma(a,c,-1.f)!=0.f));
    for(bool camera:{false,true}) for(uint32_t seed:{0u,0x12345678u^0x9e3779b9u,0x12345678u^0x85ebca6bu}) {
        g_cameraMode=camera;
        RaySet rays;
        GenerateRays(b,1024,seed,rays);
        emit(uint32_t(rays.Count()));
        size_t i=0;
        ForEachSampleRay(b,1024,seed,[&](bvhvec3 o,bvhvec3 d,float t,int32_t cost){
            for(int k=0;k<3;k++) emit(rays.O[i][k]);
            for(int k=0;k<3;k++) emit(rays.D[i][k]);
            emit(t); emit(cost); i++;
        });
        emit(MeasureTraversal(b,1024,seed));
        for(int axis=0;axis<3;axis++) {
            bvhvec3 d(0); d[axis]=1;
            rays.O.push_back(b.aabbMin); rays.D.push_back(d);
            rays.O.push_back(b.aabbMax); rays.D.push_back(-1.0f*d);
        }
        for(bool root:{false,true}) {
            double x,y,z;
            CountBinarySteps(b,rays,root,x,y,z);
            emit(x); emit(y); emit(z);
        }
        std::vector<uint32_t> visits;
        CountPassTests(b,rays,visits);
        for(auto v:visits) emit(v);
        for(unsigned threshold:{0u,8u,0xffffffffu}) {
            std::vector<float> field;
            BuildVisitField(b,visits,threshold,field);
            for(auto v:field) emit(v);
        }
    }
    g_cameraMode=true;
    RaySet fit,score;
    GenerateRays(b,1024,0x12345678u^0x9e3779b9u,fit);
    GenerateRays(b,1024,0x12345678u^0x85ebca6bu,score);
    b.SplitLeafs(4);
    b.Compact();
    std::vector<uint32_t> visits;
    CountPassTests(b,fit,visits);
    uint32_t ties,pairs;
    emit(HotChildFirst(b,visits,ties,pairs));emit(ties);emit(pairs);
    b.Compact();
    emit(b.usedNodes);
    for(uint32_t i=0;i<b.usedNodes;i++) if(i!=1) {
        auto& n=b.bvhNode[i];
        for(int k=0;k<3;k++) emit(n.aabbMin[k]);
        for(int k=0;k<3;k++) emit(n.aabbMax[k]);
        emit(n.leftFirst);emit(n.triCount);
    }
    for(uint32_t i=0;i<b.idxCount;i++) emit(b.primIdx[i]);
    CountPassTests(b,fit,visits);
    std::vector<float> field;
    BuildVisitField(b,visits,8,field);
    for(bool weighted:{false,true}){
        wide<4>(b,score,weighted?field.data():nullptr);
        wide<8>(b,score,weighted?field.data():nullptr);
    }
    return out?0:3;
}
