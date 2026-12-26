// Process boundary only. Input arrays come from the Rust test. Write initialized
// fields in native order, never pointer values, reserved nodes or padding.
#define TINYBVH_IMPLEMENTATION
#if !defined(__aarch64__)
#define TINYBVH_NO_SIMD
#endif

#include "tiny_bvh.h"
#include <cstdio>
#include <cmath>
#include <string>
#include <algorithm>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T value) {
    if (fwrite(&value,sizeof(T),1,stdout)!=1) std::abort();
}
template<class T> T read_value() {
    T x;
    if (fread(&x,sizeof(T),1,stdin)!=1) std::abort();
    return x;
}
template<class F, class V> V input() {
    F x=read_value<F>(), y=read_value<F>(), z=read_value<F>();
    return V(x,y,z);
}
template<class V> void xyz(V v) {emit(v.x); emit(v.y); emit(v.z);}

template<class F,class I,class V,class Vertex,class Tree,class R>
void run(const std::string& mode) {
    uint32_t n;
    while (fread(&n,4,1,stdin)==1) {
        auto queries=read_value<uint32_t>();
        std::vector<Vertex> vertices(n*3);
        for (auto& v:vertices) {
            auto p=input<F,V>();
            if constexpr(sizeof(F)==4) v=Vertex(p,0);
            else v=p;
        }
        Tree tree;
        tree.settings.enableThreading=false;
        tree.settings.useSIMDifavailable=mode.find("neon")==0 || mode.find("bonsai")==0;
        if(mode.find("neon")==0) tree.settings.binnedBVH=true;
        tree.settings.keepSplitting=mode.find("force")!=std::string::npos;
        tree.settings.useFullSweep=mode.find("sweep")==0;
        if(mode=="bonsai_sweep")tree.settings.bonsaiTopTree=BONSAI_TOP_FULLSWEEP;
        if(mode=="bonsai_hploc")tree.settings.bonsaiTopTree=BONSAI_TOP_HPLOC;
        if(mode=="bonsai_cheapest")tree.settings.bonsaiTopTree=BONSAI_TOP_CHEAPEST;
        if(mode=="bonsai_grid"){
            tree.settings.bonsaiGridPrims=64;
            tree.settings.bonsaiPruneFactor=0;
        }
        tree.settings.usePresplitting=mode.find("presplit")==0;
        if(mode=="presplit_raw") tree.settings.presplitPostPass=false;
        if(mode.find("presplit_sweep")==0)tree.settings.useFullSweep=true;
        if(mode=="presplit_indexed" || mode=="presplit_sweep_indexed_refit")tree.settings.presplitFactor=0.7f;
        tree.settings.useHPLOC=mode=="hploc";
        if(mode.find("weighted")==0){
            tree.c_trav=mode=="weighted_free"?0.f:1.7f;
            tree.c_int=mode=="weighted_zero_sweep"?0.f:0.85f;
            tree.settings.useSpatialSplits=mode=="weighted_hq" || mode=="weighted_post";
            tree.settings.useFullSweep=mode.find("sweep")!=std::string::npos;
            tree.settings.useHPLOC=mode=="weighted_hploc";
            tree.settings.usePresplitting=mode=="weighted_presplit";
            tree.settings.postOptimize=mode=="weighted_post";
            tree.settings.optimizeIterations=5;
            if(mode=="weighted_sweep")tree.c_int=1.3f;
        }
        if(mode.find("settings_")==0){
            auto& s=tree.settings;
            s.useSpatialSplits=mode!="settings_post";
            s.binnedBVH=true;
            s.useSIMDifavailable=mode!="settings_post";
            s.spatialSkipSmallestAxis=mode.find("axes")==std::string::npos;
            if(mode.find("low")!=std::string::npos)s.minSpatialOverlap=0;
            if(mode=="settings_high")s.minSpatialOverlap=1;
            if(mode=="settings_min_bins")tree.hqbvhbins=2;
            if(mode=="settings_max_bins")tree.hqbvhbins=128;
            if(mode=="settings_alternating"||mode=="settings_low_axes_strided_indexed"){
                tree.hqbvhbins=13;
                tree.hqbvhoddeven=true;
            }
            s.useHPLOC=mode=="settings_hploc"||mode=="settings_sweep";
            s.useFullSweep=mode=="settings_sweep";
            s.usePresplitting=s.useHPLOC||mode=="settings_ignore_presplit";
            s.postOptimize=mode.find("post")!=std::string::npos;
            s.optimizeIterations=4;
        }
        std::vector<I> indices;
        Tree blas;
        impl::BVH4_CPU<F,I> cpu4;
        impl::BVH8_CPU<F,I> cpu8;
        impl::BVHBase<F,I>* list[]={&blas,&cpu4,&cpu8};
        const bool mixed=mode.find("instances_mixed")==0;
        const bool tlas=mode.find("instances")==0;
        impl::BLASInstance<F,I> inst[7];
        struct Record{Vertex point; F pad[4];};
        std::vector<Record> records;
        if(mode.find("hq")==0){
            if(mode=="hq32")tree.hqbvhbins=32;
            if(mode=="hq_odd")tree.hqbvhoddeven=true;
            if(mode=="hq_quad_force")tree.hqLeafPrims=4;
            if(mode=="hq_indexed"){
                for(I i=0;i<3*n;i++)indices.push_back(3*n-1-i);
                tree.BuildHQ(vertices.data(),indices.data(),n);
            }else tree.BuildHQ(vertices.data(),n);
        }else if(mode.find("strided")!=std::string::npos){
            for(auto v:vertices)records.push_back({v,{F(-17),F(32),F(400),F(1)}});
            typename Tree::Slice view(&records[0].point,3*n,sizeof(Record));
            if(mode=="strided_quick")tree.BuildQuick(view);
            else if(mode=="strided_hq")tree.BuildHQ(view);
            else if(mode=="strided_hq_indexed"){
                for(I i=0;i<3*n;i++)indices.push_back(3*n-1-i);
                tree.BuildHQ(view,indices.data(),n);
            }else if(mode.find("strided_indexed")!=std::string::npos){
                for(I i=0;i<3*n;i++)indices.push_back(3*n-1-i);
                tree.Build(view,indices.data(),n);
            }else tree.Build(view);
            if(mode=="strided_refit"){
                for(auto& r:records)r.point.z+=F(0.375);
                tree.Refit();
            }
        }else if(tlas){
            blas.settings.enableThreading=false;
            blas.settings.useSIMDifavailable=false;
            if(mode.find("weighted")!=std::string::npos){
                tree.c_trav=2.75f;
                tree.c_int=0.625f;
                tree.settings.useFullSweep=true;
                tree.settings.useHPLOC=true;
                tree.settings.useSpatialSplits=true;
                tree.settings.postOptimize=true;
                blas.c_trav=0.75f;
                blas.c_int=1.125f;
            }
            blas.Build(vertices.data(),n);
            if(mixed){
                cpu4.settings.enableThreading=cpu8.settings.enableThreading=false;
                cpu4.settings.useSIMDifavailable=cpu8.settings.useSIMDifavailable=false;
                cpu4.Build(vertices.data(),n);
                cpu8.Build(vertices.data(),n);
            }
            n=7;
            for(int j=0;j<7;j++){
                if(mixed)inst[j].blasIdx=j%3;
                auto& m=inst[j].transform;
                m[0]=F(1)+F(j)*F(0.15);
                m[1]=F(j)*F(-0.125);
                m[4]=-m[1];
                m[10]=F(1)-F(j)*F(0.25);
                m[3]=F(j-3)*F(1.25);
                m[7]=F(0.75);
                m[11]=F(j)*F(-0.375);
                inst[j].mask=j==4?0:1u<<(j%3);
                if(mode.find("weighted")!=std::string::npos && j>=3) inst[j].mask<<=29;
            }
            tree.Build(inst,n,list,mixed?3:1);
            static_assert(sizeof(inst[0])==(sizeof(F)==4?192:320));
            for(auto& v:inst){
                I words[40]={};
                // Only active bytes. The last four bytes of a double record are padding.
                memcpy(words,&v,39*sizeof(F)+sizeof(v.mask));
                for(auto w:words)emit(w);
            }
            if constexpr(sizeof(F)==4) {
                BVH_GPU gpu;
                gpu.settings=tree.settings;
                gpu.c_trav=tree.c_trav;
                gpu.c_int=tree.c_int;
                gpu.Build(inst,n,list,mixed?3:1);
                emit(gpu.usedNodes);
                for(uint32_t i=0;i<gpu.usedNodes;i++)emit(gpu.bvhNode[i]);
                for(I i=0;i<n;i++)emit(gpu.bvh.primIdx[i]);
            }
        } else if (mode=="settings_low_axes_indexed" || mode=="indexed" || mode=="neon_indexed" || mode=="bonsai_indexed" || mode=="presplit_indexed" || mode=="presplit_sweep_indexed_refit" || mode=="indexed_refit" || mode=="indexed_opacity") {
            // Nonidentity index order also checks primitive identifiers.
            for (I i=0;i<3*n;i++) indices.push_back(3*n-1-i);
            tree.Build(vertices.data(),indices.data(),n);
        } else if (mode=="quick" || mode=="quick_force") tree.BuildQuick(vertices.data(),n);
        else tree.Build(vertices.data(),n);
        if (mode=="refit" || mode=="indexed_refit" || mode=="bonsai_refit" || mode=="presplit_sweep_refit" || mode=="presplit_sweep_indexed_refit") {
            for(auto& v:vertices)v.z+=F(0.375);
            tree.Refit();
        }
        if(mode=="fit" || mode=="compact") tree.settings.enableThreading=true;
        if(mode=="fit") tree.FitLeafs(2);
        if(mode=="split") tree.SplitLeafs(2);
        if(mode=="merge" || mode=="weighted_merge_force") tree.MergeLeafs(8);
        if(mode=="compact") {tree.FitLeafs(3);tree.Compact();}
        if(mode=="presplit_compact"){tree.settings.enableThreading=true;tree.Compact();}
        // N=6 leaves all boundary indices in the second allocated word.
        std::vector<uint32_t> opacity;
        if(mode=="opacity"||mode=="indexed_opacity"){
            opacity.resize(2*n);
            for(unsigned i=0;i<2*n;i++)opacity[i]=i*2654435761u+0x3918ca1u;
            tree.SetOpacityMicroMaps(opacity.data(),6);
        }
        if (mode=="quick" || mode=="indexed" || mode=="strided_indexed") {
            const F r=F(0.125);
            for (unsigned j=0;j<16;++j) {
                const auto& v=vertices[(size_t(j)*vertices.size())/16];
                const V point(v.x,v.y,v.z);
                emit(I(tree.IntersectSphere(point,F(0))));
                for(int axis=0;axis<3;++axis) for(F side:{-r,r}) {
                    V center=point;
                    center[axis]+=side;
                    for(F radius:{std::nextafter(r,F(0)),r,std::nextafter(r,F(1))})
                        emit(I(tree.IntersectSphere(center,radius)));
                }
            }
        }
        std::vector<I> walk(tree.usedNodes);
        auto count=tree.CollectNodes(0,walk.data(),tree.usedNodes);
        emit(count);
        for(I j=0;j<count;j++)emit(walk[j]);
        for(I j=0;j<std::min(count,I(4));j++){
            emit(tree.PrimCount(walk[j]));
            emit(tree.SAHCost(walk[j]));
        }
        if((mode=="sah" || mode=="indexed" || mode=="weighted") && n<=70000 && (n<=513||n>10000)){
            emit(tree.EPOCost());
            if(count>1)emit(tree.EPOCost(walk[1]));
        }
        emit(I(tree.isRefittable()));
        emit(I(tree.hasOrderedNodes()));
        emit(I(tree.isOverAABBs()));
        emit(I(tree.isOverIndices()));
        emit(I(tree.hasOpacityMicroMaps()));
        emit(I(tree.isIndexed()));
        emit(I(tree.isTLAS()));
        emit(I(tree.isBLAS()));
        emit(I(tree.hasCustomGeom()));
        emit(I(tree.usedNodes));
        emit(I(tree.NodeCount())); emit(I(tree.LeafCount()));
        emit(I(tree.PrimCount())); emit(I(tree.Depth())); emit(tree.SAHCost());
        for (I i=0;i<tree.usedNodes;i++) if(i!=1) {
            auto& node=tree.bvhNode[i];
            xyz(node.aabbMin); emit(node.leftFirst);
            xyz(node.aabbMax); emit(node.triCount);
        }
        for(I i=0;i<tree.idxCount;i++) emit(tree.primIdx[i]);
        R bundle[TINYBVH_BUNDLE_RAYS];
        for(unsigned i=0;i<queries;i++) {
            auto o=input<F,V>(), d=input<F,V>();
            F limit=read_value<F>();
            uint32_t bits=(i%8u)|((i%8u)<<29)|0x78000u;
            R ray(o,d,limit,tlas?bits:RAY_MASK_INTERSECT_ALL);
            if(tlas) {
                if(mode.find("weighted")==std::string::npos)ray.mask=i%8;
                else if(i%3!=0)ray.mask=i%3==1?bits:bits&0xffff0000u;
                emit(I(ray.mask));
            }
            else if(i<64) emit(I(tree.IntersectSphere(o,F(i%7)*F(0.125))));
            if (i & 1) ray.instIdx = ~I(i);
            if (i & 2) ray.hit.inst = I(i + 17);
            if (i<TINYBVH_BUNDLE_RAYS) bundle[i]=ray;
            xyz(ray.rD);
            emit(tinybvh_intersect_aabb(ray,tree.aabbMin,tree.aabbMax));
            auto unit=ray;
            unit.Normalize();
            xyz(unit.D);
            emit(I(tree.IsOccluded(ray)));
            emit(I(tree.Intersect(ray)));
            emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v); emit(ray.hit.prim); emit(ray.hit.inst); emit(ray.instIdx);
        }
        if(tlas && queries>=TINYBVH_BUNDLE_RAYS) {
            bool shadow[TINYBVH_BUNDLE_RAYS];
            emit(I(tree.IsOccludedBundle(bundle,shadow)));
            for(bool x:shadow)emit(I(x));
            emit(I(tree.IntersectBundle(bundle)));
            for(const auto& ray:bundle){
                emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
                emit(ray.hit.prim); emit(ray.hit.inst); emit(ray.instIdx);
            }
        }
    }
}
int main(int argc, char** argv) {
    if (argv[1][0]=='8') run<double,uint64_t,bvhdbl3,bvhdbl3,BVH_Double,RayEx>(argv[2]);
    else run<float,uint32_t,bvhvec3,bvhvec4,BVH,Ray>(argv[2]);
}
