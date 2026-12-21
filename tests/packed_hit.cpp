// Build separately for each upstream INST_IDX_BITS configuration.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;
template<class T> void emit(T x) {
    if(std::fwrite(&x,sizeof(x),1,stdout)!=1) std::abort();
}
template<class F,class I> void record(const impl::Ray<F,I>& r) {
    if constexpr(impl::bvh_packed_inst<I>) {
        // The first sixteen bytes of a packed intersection are contiguous,
        // including t, u, v, prim. Never emit the pointer or user storage.
        if(std::fwrite(&r.hit,16,1,stdout)!=1) std::abort();
    } else {
        emit(r.hit.t);emit(r.hit.u);emit(r.hit.v);emit(r.hit.prim);emit(r.hit.inst);
    }
}
template<class F,class I,class V,class Vertex> void check() {
    using R=impl::Ray<F,I>;
    using Tree=impl::BVH<F,I>;
    const I count=I(1)<<INST_IDX_BITS;
    for(I inst:{I(0),I(1),count-1,count,I(-1)})
        for(I prim:{I(0),I(7),I(0xabcdef12),I(-1)}) {
            R r(V(0),V(0,0,1),F(-0.0));
            r.hit.u=F(0.125);r.hit.v=F(-0.5);
            r.instIdx=inst<<impl::bvh_inst_shift<I>;
            r.SetHitPrim(prim);
            record(r);
        }
    std::vector<Vertex> mesh(24);
    for(I j=0;j<8;j++)for(I k=0;k<3;k++){
        Vertex& v=mesh[j*3+k];
        v.x=F(k==1);v.y=F(j*2+(k==2));v.z=0;
    }
    Tree blas,tlas;
    impl::BVH4_CPU<F,I> four;
    impl::BVH8_CPU<F,I> eight;
    impl::BVHBase<F,I>* list[]={&blas,&four,&eight};
    for(auto b:list)b->settings.enableThreading=b->settings.useSIMDifavailable=false;
    blas.Build(mesh.data(),8);four.Build(mesh.data(),8);eight.Build(mesh.data(),8);
    std::vector<impl::BLASInstance<F,I>> instances(count);
    for(I j=0;j<count;j++){
        instances[j].transform[3]=F(j*2);
        instances[j].blasIdx=j%3;
        instances[j].mask=1<<(j%3);
    }
    tlas.settings.enableThreading=tlas.settings.useSIMDifavailable=false;
    tlas.Build(instances.data(),count,list,3);
    R rays[64];
    for(I i=0;i<64;i++){
        const I j=(count-1-i)%count;
        R ray(V(F(2*j)+F(0.25),F(2*(i%8))+F(0.125),2),V(0,-0.,-1),i%11==1?F(1):F(16));
        ray.mask=i%7==3?0:7;
        rays[i]=ray;
        emit(int32_t(tlas.IsOccluded(ray)));
        emit(int32_t(tlas.Intersect(ray)));
        record(ray);
    }
    bool shadow[64];
    emit(int32_t(tlas.IsOccludedBundle(rays,shadow)));
    for(bool x:shadow)emit(int32_t(x));
    emit(int32_t(tlas.IntersectBundle(rays)));
    for(auto& r:rays)record(r);
}
int main(){
    check<float,uint32_t,bvhvec3,bvhvec4>();
    check<double,uint64_t,bvhdbl3,bvhdbl3>();
}
