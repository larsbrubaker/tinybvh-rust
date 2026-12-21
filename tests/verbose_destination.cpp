// Fresh conversions copy layout flags. Vertex index storage and SAH weights
// belong to the receiving BVH, even when the source was indexed.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

template<class T> void emit(T value) {
    if (std::fwrite(&value, sizeof(T), 1, stdout) != 1) std::abort();
}

template<class T> void metrics(const T& tree) {
    emit(uint8_t(tree.isOverIndices()));
    emit(tree.c_trav); emit(tree.c_int); emit(tree.SAHCost());
}

template<class F, class I> void run() {
    using B = tinybvh::impl::BVH<F,I>;
    using V = typename B::Vertex;
    using P = typename B::Vec3;
    using Verbose = tinybvh::impl::BVH_Verbose<F,I>;
    for (I n : {1,37}) for (int mode = 0; mode < 4; ++mode) {
        const I step = mode & 2 ? 2 : 1;
        const bool indexed = mode & 1;
        // Both interpretations have valid, identical bounds. Winding
        // differs, so the hit coordinates reveal which input was used.
        std::vector<V> vertices(3*n*step);
        std::vector<I> faces(3*n);
        for (I i = 0; i < n; ++i) {
            for (I k = 0; k < 3; ++k) {
                auto& p = vertices[(3*i+k)*step];
                p.x = F(2*i) + F(k == 1);
                p.y = F(k == 2);
                p.z = F(0);
                faces[3*i+k] = 3*i + (k == 0 ? 0 : 3-k);
            }
        }
        B source;
        source.settings.enableThreading = false;
        source.settings.useSIMDifavailable = false;
        source.c_trav = 0.75f; source.c_int = 2.5f;
        typename B::Slice slice(vertices.data(),3*n,step*sizeof(V));
        if (indexed) source.Build(slice,faces.data(),n);
        else source.Build(slice);
        auto snapshot = [&](const B& tree, bool hasFaces) {
            if (tree.isIndexed() != hasFaces || tree.isOverIndices() != indexed) std::abort();
            metrics(tree);
            emit(uint8_t(tree.isIndexed()));
            emit(tree.usedNodes);
            for (I i = 0; i < tree.usedNodes; ++i) if (i != 1) {
                const auto& a = tree.bvhNode[i];
                for (int k = 0; k < 3; ++k) emit(a.aabbMin[k]);
                for (int k = 0; k < 3; ++k) emit(a.aabbMax[k]);
                emit(a.leftFirst); emit(a.triCount);
            }
            for (I i = 0; i < n; ++i) emit(tree.primIdx[i]);
            for (I i = 0; i <= n; ++i) {
                tinybvh::impl::Ray<F,I> ray(P(F(2*i)+F(.125),F(.25),3), P(0,0,-1), F(7));
                emit(uint8_t(tree.IsOccluded(ray))); emit(tree.Intersect(ray));
                emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
                emit(ray.hit.prim); emit(ray.hit.inst);
                if (i < n && ray.hit.u != (hasFaces ? F(.25) : F(.125))) std::abort();
            }
        };
        snapshot(source,indexed);
        Verbose normal, weighted;
        normal.ConvertFrom(source);
        weighted.c_trav = 1.5f; weighted.c_int = 1.75f;
        weighted.ConvertFrom(source);
        metrics(normal);
        metrics(weighted);
        B fresh, configured;
        fresh.ConvertFrom(weighted);
        configured.c_trav = 0.625f; configured.c_int = 1.25f;
        configured.ConvertFrom(normal);
        snapshot(fresh,false);
        snapshot(configured,false);
        char path[64];
        std::snprintf(path,sizeof(path),"fresh-%d-%d",int(n),mode);
        if (!fresh.Save(path,true)) std::abort();
        auto loaded = B::Load(path);
        if (!loaded.usedNodes) std::abort();
        snapshot(loaded,false);
        source.Optimize(0);
        snapshot(source,indexed);
    }
}

int main(int argc, char** argv) {
    if (argc != 2) std::abort();
    if (*argv[1] == '4') run<float,uint32_t>();
    else run<double,uint64_t>();
}
