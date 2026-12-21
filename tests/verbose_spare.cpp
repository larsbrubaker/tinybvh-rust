// The explicit vertex count belongs to the slice. Converting back from a
// verbose tree drops the face pointer but retains even unused vertices.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

template<class T> void emit(T x) {
    if (std::fwrite(&x,sizeof(x),1,stdout) != 1) std::abort();
}

template<class F, class I> void run() {
    using B = tinybvh::impl::BVH<F,I>;
    using V = typename B::Vertex;
    using P = typename B::Vec3;
    constexpr I n = 5;
    for (I step : {1,2}) for (I extra : {1,2,3,8}) {
        const I count = n*3+extra;
        std::vector<V> vertices(count*step);
        std::vector<I> indices(3*n);
        for (I j = 0; j < count; ++j) {
            auto& p = vertices[j*step];
            if (j < n*3) {
                p.x = F(2*(j/3)) + F(j%3==1);
                p.y = F(j%3==2);
                p.z = F(0);
                indices[j] = j%3 == 1 ? j+1 : j%3 == 2 ? j-1 : j;
            } else {
                p.x = F(100+j); p.y = -F(j); p.z = F(-0.);
            }
        }
        B source;
        source.settings.enableThreading = false;
        source.settings.useSIMDifavailable = false;
        typename B::Slice slice(vertices.data(),count,step*sizeof(V));
        source.Build(slice,indices.data(),n);
        if (source.verts.count != count || !source.isIndexed()) std::abort();
        tinybvh::impl::BVH_Verbose<F,I> verbose;
        verbose.ConvertFrom(source);
        B fresh;
        fresh.ConvertFrom(verbose);
        auto snapshot = [&](B& tree, const char* stage) {
            if (tree.verts.count != count || tree.triCount != n || tree.idxCount != n ||
                tree.isIndexed() || !tree.isOverIndices()) std::abort();
            char path[64];
            std::snprintf(path,sizeof(path),"%s-%d-%d",stage,int(step),int(extra));
            if (!tree.Save(path,true)) std::abort();
            emit(uint8_t(tree.isIndexed())); emit(uint8_t(tree.isOverIndices()));
            emit(tree.PrimCount()); emit(tree.SAHCost());
            for (I i = 0; i <= n; ++i) {
                tinybvh::impl::Ray<F,I> ray(P(F(2*i)+F(.125),F(.25),3), P(0,0,-1), F(7));
                emit(uint8_t(tree.IsOccluded(ray))); emit(tree.Intersect(ray));
                emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
                emit(ray.hit.prim); emit(ray.hit.inst);
            }
        };
        char path[64];
        std::snprintf(path,sizeof(path),"fresh-%d-%d",int(step),int(extra));
        snapshot(fresh,"fresh");
        auto loaded = B::Load(path);
        snapshot(loaded,"resaved");
    }
}

int main(int argc,char** argv) {
    if (argc != 2) std::abort();
    if (*argv[1] == '4') run<float,uint32_t>();
    else run<double,uint64_t>();
}
