#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <algorithm>
#include <fstream>
#include <vector>
using tinybvh::bvhvec3;
using tinybvh::bvhvec4;
#include GEOMETRY
static std::ofstream out;
template<class T> static void emit(T v){ out.write((char*)&v,sizeof(v)); }
int main(int argc,char**argv){
    if(argc!=3)return 1;
    out.open(argv[2],std::ios::binary);
    std::vector<bvhvec4> tris;
    if(!LoadMesh(argv[1],tris))return 2;
    for(size_t i=0;i<tris.size();i+=3){
        float xyz[9];
        CanonicalTri(&tris[i],xyz);
        for(auto x:xyz)emit(x);
        emit(HashTri(xyz));
    }
    for(bool fix:{false,true}){
        GeometryFilter filter;
        auto g=AuditGeometry(tris,fix,filter);
        emit(g.nonFinite);emit(g.degenerate);emit(g.redundant);emit(g.worstCopies);
        for(float x:g.worstAt)emit(x);
        emit(uint32_t(filter.keep.size()));
        for(auto t:filter.keep)emit(t);
        for(auto v:filter.vertIdx)emit(v);
        if(!fix || (filter.keep.empty() && !g.clean()))continue;
        // Exercise every distinct upstream leaf budget. Repeated layouts
        // with the same budget share their baseline.
        for(auto t:{TGT_BVH,TGT_BVH4CPU,TGT_BVH8CWBVH,TGT_BVH4AMDHW,TGT_CWBVH8AMDHW}){
            for(bool plain:{false,true}){
                const auto b=BuildBaseline(tris,filter,g_target[t],C_TRAV,C_INT,plain);
                emit(b.sah);emit(b.epo);
            }
        }
    }
    return out?0:3;
}
