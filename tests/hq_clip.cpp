// Private BinSpatial oracle, compiled separately with -fno-access-control.
#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>

template<class T> void emit(T x) {
    if (std::fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

template<class F, class I> void run() {
    using B = tinybvh::impl::BVH<F,I>;
    using P = typename B::Vec3;
    using Fragment = typename B::Fragment;
    typename B::Vertex vertices[3]{};
    I id = 0;
    Fragment fragment{};
    B tree;
    tree.verts = typename B::Slice(vertices, 3, sizeof(vertices[0]));
    tree.primIdx = &id;
    tree.fragment = &fragment;
    uint32_t seed = 0xf26b5317;
    auto random = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return F(int(seed >> 12) - 524288) / F(131072);
    };
    for (uint32_t axis=0; axis<3; ++axis) for (int sample=0; sample<512; ++sample) {
        // Vertices exactly on planes, including both signs of zero.
        P tri[3];
        for (int j=0; j<3; ++j) {
            for (int k=0; k<3; ++k) tri[j][k] = random();
            if (sample < 64) {
                const F levels[] = {-4, -3, F(-0.0), 0, 1, 2, 3, F(3.75)};
                tri[j][axis] = levels[(sample + 3*j) % 8];
                tri[j][(axis+1)%3] = (sample >> j) & 1 ? F(-0.0) : F(0);
            }
            vertices[j] = typename B::Vertex(tri[j]);
        }
        Fragment orig{};
        orig.bmin = orig.bmax = tri[0];
        orig.Extend(tri[1]);
        orig.Extend(tri[2]);
        const uint32_t cut = (axis + sample) % 3;
        Fragment left, right;
        const uint32_t mask = tree.SplitFrag(orig,left,right,cut,
            (orig.bmin[cut]+orig.bmax[cut])*F(0.5));
        auto record = [&](const Fragment& f) {
            fragment = f;
            const uint32_t count = sample < 64 ? 8 : 2 + sample % 31;
            const F step = sample < 64 ? 1 : F(8) / F(count * 0.9999f);
            typename B::BinBox bins[32];
            I enter[32], exit[32];
            tree.BinSpatial(0,1,axis,F(-4),step,count,bins,enter,exit);
            emit(axis); emit(count); emit(step); emit(f.clipped);
            auto point = [](P v) { for (int k=0;k<3;++k) emit(v[k]); };
            for (auto p:tri) point(p);
            point(f.bmin); point(f.bmax);
            for (uint32_t i=0;i<count;++i) {
                emit(enter[i]); emit(exit[i]);
                point(B::BinBoxMin(bins[i])); point(B::BinBoxMax(bins[i]));
            }
        };
        record(orig);
        if (mask & 1) record(left);
        if (mask & 2) record(right);
    }
    tree.primIdx = nullptr;
    tree.fragment = nullptr;
}

int main(int, char** argv) {
    if (argv[1][0]=='4') run<float,uint32_t>();
    else run<double,uint64_t>();
}
