// Native Load(path, expectedTris) mutates an existing tree. Test only
// well-formed files here. The upstream reader assumes complete payloads.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T value) {
    if (std::fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
}

template<int M, class F, class I, class V> void check() {
    using Four = impl::BVH4_CPU<F,I>;
    using Eight = impl::BVH8_CPU<F,I>;
    using Cpu = std::conditional_t<M == 4, Four, Eight>;
    using Other = std::conditional_t<M == 4, Eight, Four>;
    std::vector<V> vertices;
    using P = typename Cpu::Vec3;
    for (int i = 0; i < 37; ++i)
        for (auto p : {P(i*2,0,0), P(i*2+1,0,0), P(i*2,1,0)})
            vertices.emplace_back(p);
    Cpu dst, src;
    Other other;
    impl::BVH<F,I> binary;
    dst.Build(vertices.data(), 17);
    if (!dst.Save("old")) std::abort();
    for (auto& v : vertices) v.z = F(1);
    src.Build(vertices.data(), 37);
    other.Build(vertices.data(), 37);
    binary.Build(vertices.data(), 37);
    if (!src.Save("new") || !other.Save("other") || !binary.Save("binary", true)) std::abort();
    uint32_t maps[74] = {};
    for (int i = 0; i < 37; ++i) maps[2*i] = maps[2*i+1] = (i%2 ? ~0u : 0);
    dst.SetOpacityMicroMaps(maps, 8);
    auto record = [&](bool ok) {
        emit(uint8_t(ok));
        emit(uint8_t(dst.hasOpacityMicroMaps()));
        for (int i = 0; i < 38; ++i) {
            impl::Ray<F,I> r(P(2*i+F(.125), F(.25), 3), P(0,0,-1), F(7));
            emit(uint8_t(dst.IsOccluded(r)));
            emit(dst.Intersect(r));
            emit(r.hit.t); emit(r.hit.u); emit(r.hit.v); emit(r.hit.prim); emit(r.hit.inst);
        }
    };
    record(dst.Load("new", 17));
    if constexpr (sizeof(I) == 8) record(dst.Load("new", I(37) + (uint64_t(1) << 32)));
    record(dst.Load("binary", 37));
    record(dst.Load("other", 37));
    record(dst.Load("new", 37));
    record(dst.Load("old", 37));
    dst.SetOpacityMicroMaps(nullptr, 0);
    record(dst.Load("old", 17));
}

int main(int, char** argv) {
    if (argv[1][0] == '4') {
        if (argv[2][0] == '4') check<4,float,uint32_t,bvhvec4>();
        else check<8,float,uint32_t,bvhvec4>();
    } else {
        if (argv[2][0] == '4') check<4,double,uint64_t,bvhdbl3>();
        else check<8,double,uint64_t,bvhdbl3>();
    }
}
