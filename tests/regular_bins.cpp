// BVHBINS controls the scalar object splitter independently of HQBVHBINS.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if (fwrite(&x,sizeof(x),1,stdout)!=1) std::abort();
}

template<class F,class I> void run() {
    using B = impl::BVH<F,I>;
    using P = typename B::Vec3;
    using R = typename B::Ray;
    using V = typename B::Vertex;
    for (unsigned n : {17,83,257,5201}) {
        std::vector<V> v(3*n), boxes(2*n);
        uint32_t seed = 17;
        auto next = [&]() {
            seed = seed*1664525u+1013904223u;
            return F(seed >> 25) / F(8);
        };
        for (unsigned i=0;i<n;i++) {
            F x = n==17 ? F(i%3) : next();
            F y = n==17 ? F(i%3) : next();
            F z = n==17 ? (i%2 ? -F(0) : F(0)) : next();
            F dx = (n==257 && i%7==0) ? F(8) : F(1);
            for (int k=0;k<3;k++) {
                auto& p = v[3*i+k];
                p.x = k==1 ? x+dx : x;
                p.y = k==2 ? y+1 : y;
                p.z = z;
                emit(p.x); emit(p.y); emit(p.z);
            }
            boxes[2*i] = v[3*i];
            boxes[2*i+1] = v[3*i+1];
            boxes[2*i+1].y = y+1;
        }
        auto snapshot=[](const B& tree) {
            emit(tree.usedNodes); emit(tree.idxCount); emit(tree.SAHCost());
            for (I i=0;i<tree.usedNodes;i++) if(i!=1) {
                const auto& node = tree.bvhNode[i];
                for(int j=0;j<3;j++) emit(node.aabbMin[j]);
                emit(node.leftFirst);
                for(int j=0;j<3;j++) emit(node.aabbMax[j]);
                emit(node.triCount);
            }
            for (I i=0;i<tree.idxCount;i++) emit(tree.primIdx[i]);
        };
        B tree;
        tree.settings.enableThreading=false;
        tree.settings.useSIMDifavailable=false;
        tree.settings.keepSplitting=n==17;
        tree.settings.usePresplitting=n==257;
        tree.settings.presplitFactor=.5f;
        tree.settings.presplitPostPass=false;
        tree.c_trav=1.25f;
        tree.c_int=1.75f;
        tree.Build(v.data(),n);
        snapshot(tree);
        for (unsigned j=0;j<64;j++) {
            auto& p=v[3*(j%n)];
            R ray(P(p.x+F(.25),p.y+F(.25),F(20)),P(0,0,-1),j%5?F(30):F(1));
            emit(uint8_t(tree.IsOccluded(ray)));
            emit(tree.Intersect(ray));
            emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
            emit(ray.hit.prim); emit(ray.hit.inst);
        }
        B bounds;
        bounds.settings.enableThreading=false;
        bounds.settings.keepSplitting=n==17;
        bounds.c_trav=tree.c_trav;
        bounds.c_int=tree.c_int;
        bounds.BuildAABB(boxes.data(),n);
        snapshot(bounds);
    }
}
int main() {
    run<float,uint32_t>();
    run<double,uint64_t>();
}
