// Include the original speedtest camera setup and innermost tiled loop.
#define TINYBVH_IMPLEMENTATION
#define INST_IDX_BITS 10
#include "tiny_bvh.h"
#include <algorithm>
#include <cstdio>
#include <vector>
using namespace tinybvh;
#define PART 0
#include SPEEDTEST_CAMERA
#undef PART
template<typename T> void emit(T value) {
    if (fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
}
template<class Tree> void refits(Tree& tree, bvhvec4* data, uint32_t count) {
    tree.settings.enableThreading = false;
    tree.Build(data, count);
    for (int pass = 0; pass < 10; pass++) tree.Refit();
    emit(tree.SAHCost(0));
}
#ifdef SPEED_BUILD
// Capture the unrounded arguments at the upstream print sites. Elapsed
// times vary between runs and are deliberately excluded.
void report(const char*) {}
void report(const char*,float,uint32_t nodes,float before,float after,float cost) {
    emit(nodes); emit(before); emit(after); emit(cost);
}
void report(const char*,float,int) {}
void report(const char*,uint32_t nodes,float sah) { emit(nodes); emit(double(sah)); }
template<class N,class S> void report(const char*,N nodes,S sah,float cost) {
    emit(uint32_t(nodes)); emit(double(sah)); emit(cost);
}
void report(const char*,uint32_t nodes,float sah,float epo,float cost) {
    emit(nodes); emit(double(sah)); emit(epo); emit(cost);
}
#endif
#ifdef SPEED_WORKERS
#include <atomic>
#include <thread>
BVH* mybvh;
#define TRAVERSE_2WAY_MT
#define PART 5
#include SPEEDTEST_CAMERA
#undef PART
void snapshot(int pass, Ray* rays, unsigned count) {
    emit(uint32_t(pass));
    for (unsigned i=0; i<count; i++) {
        const auto& hit=rays[i].hit;
        emit(hit.t); emit(hit.u); emit(hit.v); emit(hit.prim);
    }
}
void workers(Ray** fullBatch, unsigned Nfull) {
    Timer t;
    float traceTime;
    threadCount=4;
#define printf(...) ((void)0)
#define PrepareTest() ((void)0)
#define PART 6
#include SPEEDTEST_CAMERA
#undef PART
#undef PrepareTest
#undef printf
}
#endif
int main() {
    // FP_FAST_FMAF can differ from Rust target_feature even on the same CPU.
    // The separate product rounds to 1, while the fused result is -2^-46.
    volatile float a=1.0f+0x1p-23f, b=1.0f-0x1p-23f;
    emit(uint32_t(tinybvh_fma(a,b,-1.f)!=0.f));
    FILE* f = fopen("cpp-reference/testdata/cryteksponza.bin","rb");
    uint32_t n;
    if (!f || fread(&n,4,1,f) != 1) return 1;
    std::vector<bvhvec4> data(3*n);
    if (fread(data.data(),16,3*n,f) != 3*n) return 2;
    fclose(f);
    BVH tree;
#if !defined(SPEED_BUILD) && !defined(SPEED_WORKERS) && !defined(SPEED_CW)
    refits(tree,data.data(),n);
    { MBVH<4> four; refits(four,data.data(),n); }
    { MBVH<8> eight; refits(eight,data.data(),n); }

#endif
    // Compute the identical primary camera once, then give TestRays three
    // separate hit buffers so its warmup and reset affect the correct view.
    constexpr int i = 0;
    unsigned Nfull = 0, Nsmall = 0;
    std::vector<Ray> fullBatch[1];
    fullBatch[0].resize(480*320*16);
    Ray *smallBatch[3], *smallDiffuse[3], *shadowBatch[3];
    RayEx *doubleBatch[3], *doubleDiffuse[3], *doubleShadow[3];
    for(int k=0;k<3;k++) {
        smallBatch[k] = new Ray[480*320*2];
        smallDiffuse[k] = new Ray[480*320*2];
        doubleBatch[k] = new RayEx[480*320*2];
        doubleDiffuse[k] = new RayEx[480*320*2];
    }
#define PART 1
#include SPEEDTEST_CAMERA
#undef PART
#ifdef SPEED_WORKERS
    // The preceding optimization section leaves the full-sweep tree active.
    mybvh=&tree;
    tree.settings.enableThreading=false;
    tree.settings.useFullSweep=true;
    tree.Build(data.data(),n);
    tree.Optimize(50,true);
    Ray* primary[] = { fullBatch[0].data() };
    workers(primary,Nfull);
#elif !defined(SPEED_BUILD) && !defined(SPEED_CW)
    emit(Nfull);
    emit(Nsmall);
    for (const Ray& r : fullBatch[0]) {
        emit(r.D.x); emit(r.D.y); emit(r.D.z);
    }
#endif
    std::vector<Ray>().swap(fullBatch[0]);
    for (int k=1;k<3;k++) {
        std::copy_n(smallBatch[0],Nsmall,smallBatch[k]);
        std::copy_n(doubleBatch[0],Nsmall,doubleBatch[k]);
    }
#ifdef SPEED_BUILD
    BVH sweep, presplit;
    BVH *mybvh=&tree, *sweepbvh=&sweep, *presplitbvh=&presplit;
    BVH_Double dbl, *bvh_double=&dbl;
    tree.settings.enableThreading=sweep.settings.enableThreading=false;
    presplit.settings.enableThreading=dbl.settings.enableThreading=false;
    auto* triangles=data.data();
    int verts=int(data.size());
    Timer t;
    float buildTime, avgCost;
    tree.Build(triangles,n);
#define BUILD_MIDPOINT
#define BUILD_REFERENCE
#define BUILD_FULLSWEEP
#define BUILD_PRESPLIT
#define BUILD_PRESPLIT_POST
#define BUILD_DOUBLE
#define BUILD_AVX
#define BUILD_NEON
#define BUILD_SBVH
#define printf(...) report(__VA_ARGS__)
#define PART 3
#include SPEEDTEST_CAMERA
#undef PART
#undef printf
    tinybvh::free64(triEx);
#ifdef SPEED_OPT
    float optimizeTime;
#define PrepareTest() ((void)0) // Cache eviction only affects timing.
#define TRAVERSE_OPTIMIZED_ST
#define printf(...) report(__VA_ARGS__)
#define PART 4
#include SPEEDTEST_CAMERA
#undef PART
#undef printf
#undef PrepareTest
#endif
#elif defined(SPEED_CW)
    // The example guards the timing display with BVH_USEAVX. The host
    // implementation itself is also available on scalar and NEON builds.
    BVH8_CWBVH compressed;
    compressed.settings.enableThreading=false;
    compressed.BuildHQ(data.data(),n);
    emit(compressed.usedBlocks);
    for (uint32_t j=0; j<compressed.usedBlocks; ++j) emit(compressed.bvh8Data[j]);
    emit(compressed.usedTriBlocks);
    for (uint32_t j=0; j<compressed.usedTriBlocks; ++j) emit(compressed.bvh8Tris[j]);
    TestRays(&compressed,smallBatch,Nsmall,3);
    for (unsigned j=0; j<Nsmall; ++j) {
        const auto& hit=smallBatch[0][j].hit;
        emit(hit.t); emit(hit.u); emit(hit.v); emit(hit.prim);
    }
#elif !defined(SPEED_WORKERS)
    auto hits=[&](auto& bvh,auto* batch){
        for(unsigned j=0;j<Nsmall;j++) {
            auto r=batch[j];
            r.hit.t=bvh_far<decltype(r.hit.t)>;
            emit(bvh.Intersect(r));
            emit(r.hit.t); emit(r.hit.u); emit(r.hit.v); emit(r.hit.prim);
        }
    };
    hits(tree,smallBatch[0]);
    BVH *mybvh=&tree, *ref_bvh=&tree;
    int verts=int(data.size());
    auto* triangles=data.data();
    float *refDist,refU,refV,traceTime;
    unsigned refOccluded[3], *refOccl[3];
    // C++ leaves constructor argument evaluation order to the compiler.
    int sequence=0;
    auto next=[&](){return float(++sequence);};
    const bvhvec3 order(next(),next(),next());
    emit(uint32_t(order.x));
#define PART 2
#include SPEEDTEST_CAMERA
#undef PART
    delete[] refDist;
    for(auto batch:{smallDiffuse,shadowBatch})
        for(int k=0;k<3;k++)for(unsigned j=0;j<Nsmall;j++){
            auto& r=batch[k][j];
            emit(r.O.x);emit(r.O.y);emit(r.O.z);
            emit(r.D.x);emit(r.D.y);emit(r.D.z);emit(r.hit.t);
        }
    auto secondary=[&](auto& bvh, auto** diffuse, auto** shadow) {
        for(int k=0;k<3;k++)hits(bvh,diffuse[k]);
        for(int k=0;k<3;k++)for(unsigned j=0;j<Nsmall;j++)
            emit(uint8_t(bvh.IsOccluded(shadow[k][j])));
    };
    secondary(tree,smallDiffuse,shadowBatch);
    std::vector<bvhdbl3> vertices(data.size());
    for (size_t j=0; j<data.size(); j++)
        vertices[j] = bvhdbl3(data[j].x, data[j].y, data[j].z);
    auto trace=[&](auto& bvh) {
        emit(bvh.SAHCost(0));
        hits(bvh,doubleBatch[0]);
        secondary(bvh,doubleDiffuse,doubleShadow);
    };
    {
        BVH_Double binary;
        binary.settings.enableThreading = false;
        binary.Build(vertices.data(),n);
        trace(binary);
    }
    {
        BVH4_Double packed;
        packed.settings.enableThreading = false;
        packed.BuildHQ(vertices.data(),n);
        trace(packed);
    }
    auto hq=[&](auto& bvh) {
        bvh.settings.enableThreading=false;
        bvh.BuildHQ(data.data(),n);
        hits(bvh,smallBatch[0]);
        secondary(bvh,smallDiffuse,shadowBatch);
    };
    { BVH binary; hq(binary); }
    { BVH_GPU gpu; hq(gpu); }
    { BVH4_CPU four; hq(four); }
    { BVH8_CPU eight; hq(eight); }
#ifdef SPEED_OPT
    BVH8_CPU optimized;
    optimized.settings.enableThreading=false;
    optimized.Build(data.data(),n);
    optimized.Optimize(50,true);
    hits(optimized,smallBatch[0]);
    secondary(optimized,smallDiffuse,shadowBatch);
#endif
    for(int k=0;k<3;k++) {
        free64(shadowBatch[k]); free64(doubleShadow[k]); delete[] refOccl[k];
    }
#endif
    for(int k=0;k<3;k++) {
        delete[] smallBatch[k]; delete[] smallDiffuse[k];
        delete[] doubleBatch[k]; delete[] doubleDiffuse[k];
    }
}
