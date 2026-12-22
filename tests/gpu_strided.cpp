// Exercise the Slice overloads directly, including real shared indices,
// nonzero per-vertex data and records beyond the last complete triangle.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if (fwrite(&x,sizeof(x),1,stdout)!=1) std::abort();
}
static void dump(BVH_GPU& g) {
    emit(g.allocatedNodes); emit(g.usedNodes);
    emit(g.bvh.idxCount);
    emit(g.SAHCost(0));
    emit(uint8_t(g.isOverIndices())); emit(uint8_t(g.isRefittable()));
    for (uint32_t i=0;i<g.bvh.idxCount;i++) emit(g.bvh.primIdx[i]);
    for (uint32_t i=0;i<g.usedNodes;i++) emit(g.bvhNode[i]);
    emit(g.orderedVerts.count);
    for (uint32_t i=0;i<g.orderedVerts.count;i++) emit(g.orderedVerts[i]);
    if (!g.orderedVerts.count) return;
    for (int i=0;i<256;i++) {
        Ray r(bvhvec3(float(i%16)/16,float(i/16)/16,2), bvhvec3(-0.f,0,-1), i%5 ? 4.f : 1.f);
        emit(uint8_t(g.IsOccluded(r))); emit(g.Intersect(r));
        emit(r.hit.t); emit(r.hit.u); emit(r.hit.v); emit(r.hit.prim); emit(r.hit.inst);
    }
}
int main() {
    for (uint32_t n : {1u,37u,257u,1025u}) {
        struct Record { bvhvec4 prefix, point, extra; };
        std::vector<Record> v(3*n+2);
        std::vector<uint32_t> ids(3*n);
        uint32_t seed=77;
        auto rnd=[&](){ seed=seed*1664525+1013904223; return float(seed>>16)/65536; };
        FILE* f=nullptr;
        if (n==257) {
            f=fopen("cpp-reference/testdata/bunny.bin","rb");
            if (!f || fseek(f,4,SEEK_SET)) std::abort();
        }
        for (uint32_t i=0;i<3*n;i++) {
            auto& p=v[i].point;
            if (f) {
                if (fread(&p,16,1,f)!=1) std::abort();
            } else {
                p.x=rnd(); p.y=rnd(); p.z=rnd();
            }
            p.w=i%7 ? float(i)/16 : -0.f;
            ids[i]=i%3==0 && i>0 ? i-1 : i;
        }
        if (f) fclose(f);
        for (bool indexed : {false,true}) for (bool hq : {false,true}) {
            BVH_GPU g;
            g.settings.enableThreading=false;
            g.settings.useSIMDifavailable=false;
            g.c_trav=1.75f; g.c_int=.625f;
            BVH_GPU::Slice s(&v[0].point,3*n+2,sizeof(Record));
            if (hq) {
                if (indexed) g.BuildHQ(s,ids.data(),n); else g.BuildHQ(s);
            } else {
                if (indexed) g.Build(s,ids.data(),n); else g.Build(s);
            }
            dump(g);
            for (bool compact : {true,false}) {
                BVH_GPU other;
                other.ConvertFrom(g.bvh,compact);
                emit(other.allocatedNodes);
            }
            if (n>1) { g.Optimize(2,8); dump(g); }
        }
    }
}
