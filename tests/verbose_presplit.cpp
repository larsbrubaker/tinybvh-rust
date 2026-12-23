// The binary destination retains its own build settings and index buffer.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if (std::fwrite(&x, sizeof(T), 1, stdout) != 1) std::abort();
}

template<class F, class I> void run(char mode, bool sweep, bool compact, bool refit) {
    const bool indexed = mode != '0';
    const bool paddedVertices = mode == '1';
    using B = impl::BVH<F,I>;
    using V = typename B::Vertex;
    using P = typename B::Vec3;
    constexpr I n = 37;
    // Provide valid spare faces for Save and spare vertex triples for
    // fresh destinations, which receive the vertices but no face buffer.
    std::vector<V> verts;
    std::vector<I> faces;
    for (I i=0; i<(indexed ? 3*n : n); ++i) {
        F x = F(2*(i%n));
        for (P p : {P(x,0,0), P(x+F(1.5),0,0), P(x,1,0)}) {
            verts.emplace_back(p);
            if constexpr (sizeof(F)==4) verts.back().w=0;
        }
        for (I k : {0,2,1}) faces.push_back(3*(i%n)+k);
    }
    B source;
    source.settings.useSIMDifavailable = source.settings.enableThreading = false;
    source.settings.usePresplitting = true;
    source.settings.presplitFactor = 1.5f;
    source.settings.useFullSweep = sweep;
    source.settings.bonsaiGridPrims = 72;
    source.hqbvhbins = 12;
    source.hqbvhoddeven = true;
    source.hqLeafPrims = 3;
    typename B::Slice slice(verts.data(), paddedVertices ? I(verts.size()) : 3*n, sizeof(V)), none(nullptr,0,0);
    if (compact) source.c_trav = 3.f;
    if (indexed) source.Build(slice, faces.data(), n);
    else source.Build(slice);
    if (compact) {
        source.Compact();
        if (source.idxCount >= source.triCount) std::abort();
    }
    if (source.triCount <= n || source.triCount > 3*n || !source.Save("input",true)) std::abort();
    B loaded, fresh;
    if (!loaded.Load("input",none)) std::abort();
    impl::BVH_Verbose<F,I> verbose;
    verbose.ConvertFrom(loaded);
    // Refit the same saved soup through the verbose representation. Each
    // fragment should now cover the complete triangle in its new position.
    if (refit) {
        // Load allocated mutable vertices. Slice indexing gives a const view.
        for (I i=0; i<3*n; ++i) const_cast<V&>(loaded.verts[i]).z = F(i/3 % 5) * F(.25);
        verbose.Refit();
    }
    loaded.ConvertFrom(verbose);
    fresh.settings.useSIMDifavailable = fresh.settings.enableThreading = false;
    fresh.ConvertFrom(verbose);
    for (B* b : {&loaded,&fresh}) {
        const bool same = b == &loaded;
        const char* path = same ? "retained" : "fresh";
        B restored;
        if (b->settings.usePresplitting != same || b->isIndexed() != (same && indexed)
            || !b->Save(path,true) || !restored.Load(path,none)) std::abort();
        for (B* tree : {b,&restored}) for (I i=0; i<=n; ++i) {
            impl::Ray<F,I> ray(P(F(2*i)+F(.125),F(.25),3),P(0,0,-1),F(7));
            emit(uint8_t(tree->IsOccluded(ray)));
            emit(tree->Intersect(ray));
            emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
            emit(ray.hit.prim); emit(ray.hit.inst);
        }
    }
}

int main(int, char** argv) {
    const bool sweep = argv[3][0]!='0', compact = argv[4][0]=='1';
    if (argv[1][0]=='4') run<float,uint32_t>(argv[2][0],sweep,compact,argv[3][0]=='2');
    else run<double,uint64_t>(argv[2][0],sweep,compact,argv[3][0]=='2');
}
