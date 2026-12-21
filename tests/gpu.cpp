#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <vector>
#include <cstdio>
#include <cstring>
using namespace tinybvh;

template<typename T> void emit(const T& v){
    if(std::fwrite(&v,sizeof(T),1,stdout)!=1)std::abort();
}
// Direct BVH_GPU builds propagate costs to BVH2. ConvertFrom instead
// retains the target's costs even if the input has a different cost model.
void weighted(const std::vector<bvhvec4>& verts) {
    std::vector<uint32_t> ids(verts.size());
    for(uint32_t i=0;i<ids.size();i++)ids[i]=uint32_t(ids.size()-1-i);
    for(int mode=0;mode<4;mode++){
        BVH_GPU dst;
        dst.settings.enableThreading=false;
        dst.settings.useSIMDifavailable=false;
        dst.c_trav=1.75f;
        dst.c_int=.625f;
        BVH source;
        source.settings.enableThreading=false;
        source.settings.useSIMDifavailable=false;
        if(mode==0) dst.Build(verts.data(),8192);
        if(mode==1) dst.Build(verts.data(),ids.data(),8192);
        if(mode==2) dst.BuildHQ(verts.data(),ids.data(),8192);
        if(mode==3){
            source.Build(verts.data(),8192);
            dst.ConvertFrom(source);
        }
        emit(dst.usedNodes);
        for(uint32_t i=0;i<dst.usedNodes;i++)emit(dst.bvhNode[i]);
        emit(dst.orderedVerts.count);
        for(uint32_t i=0;i<dst.orderedVerts.count;i++)emit(dst.orderedVerts[i]);
        for(int i=0;i<1024;i++){
            Ray r(bvhvec3(.5f,.5f,-1.f),bvhvec3(.1f,float(i)/1024.f-.5f,2.f),i%3?BVH_FAR:.65f);
            emit(uint32_t(dst.IsOccluded(r)));
            emit(dst.Intersect(r));
            emit(r.hit.t);emit(r.hit.u);emit(r.hit.v);emit(r.hit.prim);
        }
    }
}
void weightedWide(const std::vector<bvhvec4>& verts) {
    std::vector<uint32_t> ids(verts.size());
    for(uint32_t i=0;i<ids.size();i++)ids[i]=uint32_t(ids.size()-1-i);
    for(int mode=0;mode<3;mode++){
        auto build=[&](auto& dst){
            dst.settings.enableThreading=false;
            dst.settings.useSIMDifavailable=false;
            dst.c_trav=1.75f;
            dst.c_int=.625f;
            if(mode==0) dst.Build(verts.data(),8192);
            if(mode==1) dst.Build(verts.data(),ids.data(),8192);
            if(mode==2) dst.BuildHQ(verts.data(),ids.data(),8192);
            emit(dst.usedBlocks);
        };
        auto trace=[](auto& layout){
            for(int i=0;i<1024;i++){
                Ray r(bvhvec3(.5f,.5f,-1.f),bvhvec3(.1f,float(i)/1024.f-.5f,2.f),i%3?BVH_FAR:.65f);
                emit(layout.Intersect(r));
                emit(r.hit.t);emit(r.hit.u);emit(r.hit.v);emit(r.hit.prim);
            }
        };
        BVH8_CWBVH cw;
        build(cw);
        for(uint32_t i=0;i<cw.usedBlocks;i++)emit(cw.bvh8Data[i]);
        emit(cw.usedTriBlocks);
        for(uint32_t i=0;i<cw.usedTriBlocks;i++)emit(cw.bvh8Tris[i]);
        trace(cw);
#ifndef CWBVH_COMPRESSED_TRIS
        BVH4_GPU four;
        build(four);
        for(uint32_t i=0;i<four.usedBlocks;i++)emit(four.bvh4Data[i]);
        trace(four);
        BVH4_AMD_HW amd;
        build(amd);
        for(uint32_t i=0;i<amd.usedBlocks;i++)emit(amd.bvh4Data[i]);
        CWBVH8_AMD_HW gfx;
        build(gfx);
        for(uint32_t i=0;i<gfx.usedBlocks;i++)emit(gfx.bvh8Data[i]);
#endif
    }
}
// Input convention shared with demo/src/minimal.rs. The reference uses
// BVH_GPU::Intersect on the host, independent of WebGPU availability.
void batch(bool includeAmd, bool compressedWide){
    uint64_t state=1;
    auto random=[&](){state=state*16807%2147483647;return float(state)/2147483647.f;};
    std::vector<bvhvec4> vertices(8192*3);
    for(unsigned j=0;j<8192;j++){
        const float x=random(),y=random(),z=random();
        for(int k=0;k<3;k++){
            auto& v=vertices[3*j+k];
            v.x=x+.1f*random();v.y=y+.1f*random();v.z=z+.1f*random();v.w=0.f;
        }
    }
    if(compressedWide){
        BVH8_CWBVH cw;
        cw.settings.enableThreading=false;
        cw.settings.useSIMDifavailable=false;
        cw.c_trav=1.75f;
        cw.c_int=.625f;
        cw.BuildHQ(vertices.data(),8192);
        for(unsigned j=0;j<1024;j++){
            bvhvec3 origin(.5f,.5f,-1.f), direction(.1f,random()-.5f,2.f);
            if(j>=512){
                if(j&1) direction.x=-direction.x;
                if(j&2) direction.y=-direction.y;
                if(j&4) origin.z=2.f,direction.z=-2.f;
                direction.y*=3.f;
            }
            Ray ray(origin,direction);
            cw.Intersect(ray);
            emit(ray.hit.t);emit(ray.hit.u);emit(ray.hit.v);emit(ray.hit.prim);
            const float limit=.5f+float(j%32)/64.f;
            Ray shadow(origin,direction,limit);
            emit(uint32_t(cw.IsOccluded(shadow)));
        }
        return;
    }
    BVH tree;
    tree.settings.enableThreading=false;
    tree.Build(vertices.data(),8192);
    BVH_GPU gpu;
    gpu.ConvertFrom(tree);
    for(int j=0;j<1024;j++){
        Ray r(bvhvec3(.5f,.5f,-1.f),bvhvec3(.1f,random()-.5f,2.f));
        gpu.Intersect(r);
        emit(r.hit.t);emit(r.hit.u);emit(r.hit.v);emit(r.hit.prim);
    }
    if(includeAmd){
        weighted(vertices);
        weightedWide(vertices);
        BVH4_AMD_HW amd;
        amd.settings.enableThreading=false;
        amd.BuildHQ(vertices.data(),8192);
        emit(amd.usedBlocks);
        for(uint32_t i=0;i<amd.usedBlocks;i++)emit(amd.bvh4Data[i]);
    }
}
#ifndef CWBVH_COMPRESSED_TRIS
void gfx12Build(const bvhvec4* vertices,uint32_t count,bool hq){
    CWBVH8_AMD_HW gfx;
    gfx.settings.enableThreading=false;
    if(hq)gfx.BuildHQ(vertices,count);
    else gfx.Build(vertices,count);
    emit(gfx.usedBlocks);
    for(uint32_t i=0;i<gfx.usedBlocks;i++)emit(gfx.bvh8Data[i]);
}
#endif
int main(int argc,char** argv){
    batch(argc==1,argc==2 && std::strcmp(argv[1],"cw")==0);
    if(argc>1)return 0;
    static_assert(sizeof(BVH_GPU::BVHNode)==64);
    auto file=std::fopen("cpp-reference/testdata/bunny.bin","rb");
    uint32_t count;
    if(!file || std::fread(&count,4,1,file)!=1)return 1;
    std::vector<bvhvec4> vertices(3*count);
    if(std::fread(vertices.data(),16,3*count,file)!=3*count)return 2;
    std::fclose(file);
#ifndef CWBVH_COMPRESSED_TRIS
    gfx12Build(vertices.data(),count,false);
    gfx12Build(vertices.data(),count,true);
#endif
    for(uint32_t i=0;i<3*count;i++)vertices[i].w=float(i%17);
    std::vector<uint32_t> indices(3*count);
    for(uint32_t i=0;i<3*count;i++)indices[i]=3*count-1-i;
    for(uint32_t mode=0;mode<4;mode++){
        BVH tree;
        tree.settings.enableThreading=false;
        if(mode==0)tree.Build(vertices.data(),1);
        if(mode==1)tree.BuildQuick(vertices.data(),count);
        if(mode==2)tree.Build(vertices.data(),count);
        if(mode==3)tree.Build(vertices.data(),indices.data(),count);
        BVH_GPU gpu;
        gpu.ConvertFrom(tree);
        emit(gpu.usedNodes);
        for(uint32_t i=0;i<gpu.usedNodes;i++)emit(gpu.bvhNode[i]);
        emit(gpu.orderedVerts.count);
        for(uint32_t i=0;i<gpu.orderedVerts.count;i++)emit(gpu.orderedVerts[i]);
        // Upstream omits vertex data for a single root leaf.
        if(gpu.orderedVerts.count){
            for(int y=0;y<64;y++)for(int x=0;x<64;x++){
                bvhvec3 p=tree.aabbMin+(tree.aabbMax-tree.aabbMin)*bvhvec3((x+.5f)/64,(y+.5f)/64,1.25f);
                Ray ray(p,bvhvec3(0,-0.f,-1),x%3?BVH_FAR:1.f);
                emit(uint32_t(gpu.IsOccluded(ray)));
                emit(gpu.Intersect(ray));
                emit(ray.hit.t);emit(ray.hit.u);emit(ray.hit.v);emit(ray.hit.prim);
            }
        }
        MBVH<4> wide;
        wide.settings.enableThreading=false;
        wide.ConvertFrom(tree);
        BVH4_GPU four;
        four.ConvertFrom(wide);
        emit(four.usedBlocks);
        for(uint32_t i=0;i<four.usedBlocks;i++)emit(four.bvh4Data[i]);
        for(int y=0;y<64;y++)for(int x=0;x<64;x++){
            bvhvec3 p=tree.aabbMin+(tree.aabbMax-tree.aabbMin)*bvhvec3((x+.5f)/64,(y+.5f)/64,1.25f);
            Ray ray(p,bvhvec3(0,-0.f,-1),x%3?BVH_FAR:1.f);
            emit(four.Intersect(ray));
            emit(ray.hit.t);emit(ray.hit.u);emit(ray.hit.v);emit(ray.hit.prim);
        }
        tree.SplitLeafs(3);
        MBVH<8> eight;
        eight.settings.enableThreading=false;
        eight.leafPrimLimit=3;
        eight.ConvertFrom(tree,true);
        BVH8_CWBVH cw;
        cw.ConvertFrom(eight,true);
        emit(cw.usedBlocks);
        for(uint32_t i=0;i<cw.usedBlocks;i++)emit(cw.bvh8Data[i]);
        emit(cw.usedTriBlocks);
        for(uint32_t i=0;i<cw.usedTriBlocks;i++)emit(cw.bvh8Tris[i]);
        for(int y=0;y<64;y++)for(int x=0;x<64;x++){
            bvhvec3 p=tree.aabbMin+(tree.aabbMax-tree.aabbMin)*bvhvec3((x+.5f)/64,(y+.5f)/64,y&1?1.25f:-0.25f);
            Ray ray(p,bvhvec3(x&1?0.125f:-0.125f,x&2?0.0625f:-0.0625f,y&1?-1:1),x%3?BVH_FAR:1.f);
            emit(cw.Intersect(ray));
            emit(ray.hit.t);emit(ray.hit.u);emit(ray.hit.v);emit(ray.hit.prim);
        }
#ifndef CWBVH_COMPRESSED_TRIS
        tree.SplitLeafs(2);
        MBVH<8> gfx;
        gfx.settings.enableThreading=false;
        gfx.leafPrimLimit=2;
        gfx.ConvertFrom(tree);
        CWBVH8_AMD_HW gfx12;
        gfx12.ConvertFrom(gfx);
        emit(gfx12.usedBlocks);
        for(uint32_t i=0;i<gfx12.usedBlocks;i++)emit(gfx12.bvh8Data[i]);
        tree.SplitLeafs(1);
        MBVH<4> hardware;
        hardware.settings.enableThreading=false;
        hardware.leafPrimLimit=0;
        hardware.ConvertFrom(tree);
        BVH4_AMD_HW amd;
        amd.ConvertFrom(hardware);
        emit(amd.usedBlocks);
        for(uint32_t i=0;i<amd.usedBlocks;i++)emit(amd.bvh4Data[i]);
#endif
    }
}
