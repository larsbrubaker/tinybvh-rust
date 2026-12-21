// Process boundary only. Input arrays come from the Rust test. Write initialized
// fields in native order, never pointer values, reserved nodes or padding.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#define NO_THREADED_BUILDS
#include "tiny_bvh.h"
#include <cstdio>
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
void run(bool sah) {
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
        if (sah) tree.Build(vertices.data(),n);
        else tree.BuildQuick(vertices.data(),n);
        emit(I(tree.usedNodes));
        emit(I(tree.NodeCount())); emit(I(tree.LeafCount()));
        emit(I(tree.PrimCount())); emit(I(tree.Depth())); emit(tree.SAHCost());
        for (I i=0;i<tree.usedNodes;i++) if(i!=1) {
            auto& node=tree.bvhNode[i];
            xyz(node.aabbMin); emit(node.leftFirst);
            xyz(node.aabbMax); emit(node.triCount);
        }
        for(unsigned i=0;i<n;i++) emit(tree.primIdx[i]);
        for(unsigned i=0;i<queries;i++) {
            auto o=input<F,V>(), d=input<F,V>();
            R ray(o,d,read_value<F>());
            xyz(ray.rD);
            emit(tinybvh_intersect_aabb(ray,tree.aabbMin,tree.aabbMax));
            auto unit=ray;
            unit.Normalize();
            xyz(unit.D);
            emit(I(tree.IsOccluded(ray)));
            emit(I(tree.Intersect(ray)));
            emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v); emit(ray.hit.prim);
        }
    }
}
int main(int argc, char** argv) {
    if (argv[1][0]=='8') run<double,uint64_t,bvhdbl3,bvhdbl3,BVH_Double,RayEx>(argc>2);
    else run<float,uint32_t,bvhvec3,bvhvec4,BVH,Ray>(argc>2);
}
