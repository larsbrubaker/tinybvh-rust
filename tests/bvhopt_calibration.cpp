// Execute the pinned cost fit with reproducible clock readings. The Rust
// test also replays the individual traversal samples through the same fit.
#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <algorithm>
#include <fstream>
#include <vector>
#include <memory>
using tinybvh::bvhvec3;
using tinybvh::bvhvec4;
static const uint32_t STACK_SIZE=TINYBVH_STACK_SIZE;
static std::ofstream out;
template<class T> static void emit(T v){out.write((char*)&v,sizeof(v));}
struct RaySet;
template<class T> static double WideTime(const T&,const RaySet&,uint32_t);
#include CALIBRATION
static size_t tick=0, warmup=0;
template<class T> static double WideTime(const T& tree,const RaySet& rays,uint32_t runs) {
    // Count by call number so that changing traversal order changes the fit.
    const size_t k=tick++;
    if(k<32+warmup){
        float sink=0;
        for(size_t i=0;i<rays.Count();i++){
            tinybvh::Ray ray(rays.O[i],rays.D[i]);
            tree.Intersect(ray);
            sink+=ray.hit.t==BVH_FAR?0:ray.hit.t;
        }
        emit(sink);
    }
    return 100.0+double((k*223+7)%503)/16;
}
static void result(const CostFit& f){
    emit(f.points);emit(f.groups);emit(f.cTrav);emit(f.cInt);
    for(double v:{f.r2,f.r2Pooled,f.corr,f.residual,f.noise,f.r2WithSize,f.nsPerMB,f.nsPerNode,f.nsPerPrim})emit(v);
    emit(uint32_t(f.usable));
    emit(uint32_t(strlen(f.why)));out.write(f.why,strlen(f.why));
}
static void samples(const std::vector<CalPoint>& pt,uint32_t groups){
    emit(uint32_t(pt.size())); emit(groups);
    for(const auto& p:pt){
        emit(p.bucket);
        for(double x:{p.n,p.p,p.ns,p.err,p.mb,p.leaves})emit(x);
    }
    result(SolveCostFit(pt,groups));
}
int main(int argc,char**argv){
    if(argc!=3)return 1;
    out.open(argv[2],std::ios::binary);
    std::vector<bvhvec4> mesh;
    if(!LoadMesh(argv[1],mesh))return 2;
    tinybvh::BVH ref;
    ref.settings.bonsaiTopTree=tinybvh::BONSAI_TOP_CHEAPEST;
    ref.Build(mesh.data(),mesh.size()/3);
    SampleRNG r(1),first(1);
    bvhvec3 probe(r.f(),r.f(),r.f());
    emit(uint32_t(probe.x!=first.f()));
    volatile float a=1.0f+0x1p-23f,b=1.0f-0x1p-23f;
    emit(uint32_t(tinybvh::tinybvh_fma(a,b,-1.f)!=0.f));
    RaySet rays,bucket[4];
    GenerateRays(ref,24576,0x12345678u^0x9e3779b9u,rays);
    uint32_t groups=SplitRaysByWork(ref,rays,bucket,4,4000);
    emit(groups);
    for(unsigned g=0;g<groups;g++){
        emit(uint32_t(bucket[g].Count()));
        for(size_t i=0;i<bucket[g].Count();i++)
            for(auto v:{bucket[g].O[i],bucket[g].D[i]})
                for(int k=0;k<3;k++)emit(v[k]);
    }
    for(uint32_t target=0;target<TGT_COUNT;target++) {
        tick=0;
        warmup=target>=TGT_BVH4CPU;
        result(CalibrateCostModel(target,g_target[target],mesh,rays,5,false));
        emit(uint32_t(tick));
    }
    // Distinguish all decisions, including singular size fits, clamps,
    // insufficient samples, correlated counts, noise and nonpositive costs.
    for(int mode=0;mode<15;mode++){
        std::vector<CalPoint> pt;
        for(int i=0;i<(mode==0?7:32);i++){
            double n=1+i%4,p=1+(i/4)%4,mb=mode==3?n:((i*13)%11)*.15;
            if(mode==1)p=n;
            if(mode==2)p=100*n+p;
            double ca=mode==4?-1:1,cb=(mode==5||mode==6)?-2:mode==7?.01:mode==8?75:2;
            double ns=mode==9?1:20+ca*n+cb*p+(i/16)*4;
            if(mode==10)ns+=mb*30;
            if(mode==11)ns+=mb*.01;
            if(mode==12)ns+=mb*.9;
            double err=mode==13?100:.02;
            pt.push_back({n,p,ns,err,mb,mode==6?p*.25:1,"test",uint32_t(i/16)});
        }
        samples(pt,2);
    }
    return out?0:3;
}
