#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

template<class T> void emit(T x) {
    if (fwrite(&x, sizeof x, 1, stdout) != 1) std::abort();
}

template<class T> void layout(std::initializer_list<size_t> offsets) {
    emit(uint32_t(sizeof(T)));
    emit(uint32_t(alignof(T)));
    for (size_t offset : offsets) emit(uint32_t(offset));
}

template<class N> void wide() {
    layout<N>({offsetof(N,aabbMin), offsetof(N,firstTri), offsetof(N,aabbMax),
               offsetof(N,triCount), offsetof(N,child), offsetof(N,childCount), offsetof(N,dummy)});
}

template<class F, class I> void binary() {
    using B = tinybvh::impl::BVH<F,I>;
    using N = typename B::BVHNode;
    using V = typename tinybvh::impl::BVH_Verbose<F,I>::BVHNode;
    using W4 = typename tinybvh::impl::MBVH<4,F,I>::MBVHNode;
    using W8 = typename tinybvh::impl::MBVH<8,F,I>::MBVHNode;
    layout<N>({offsetof(N,aabbMin), offsetof(N,leftFirst), offsetof(N,aabbMax), offsetof(N,triCount)});
    layout<V>({offsetof(V,aabbMin), offsetof(V,left), offsetof(V,aabbMax), offsetof(V,right),
               offsetof(V,triCount), offsetof(V,firstTri), offsetof(V,parent)});
    wide<W4>(); wide<W8>();
    N n{};
    V v{};
    W4 a{};
    W8 b{};
    uint32_t seed = 0x97a235u;
    auto rnd = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return (F(seed >> 8) - F(8388608)) / F(65536);
    };
    for (int i=0; i<512; ++i) {
        for (int d=0; d<3; ++d) {
            F x = rnd(), y = rnd();
            n.aabbMin[d] = i < 8 ? F(-0.) : (x < y ? x : y);
            n.aabbMax[d] = i < 8 ? F((i >> d) & 1) : (x > y ? x : y);
        }
        v.aabbMin = n.aabbMin;
        v.aabbMax = n.aabbMax;
        n.triCount = v.triCount = a.triCount = b.triCount =
            i % 3 == 0 ? I(0) : i % 3 == 1 ? I(1) : ~I(0);
        emit(uint8_t(n.isLeaf())); emit(uint8_t(v.isLeaf()));
        emit(uint8_t(a.isLeaf())); emit(uint8_t(b.isLeaf()));
        emit(n.SurfaceArea()); emit(v.SA());
        for (int d=0; d<3; ++d) {
            auto lo = n.aabbMin, hi = n.aabbMax;
            for (F x : {n.aabbMin[d], n.aabbMax[d], rnd(), std::numeric_limits<F>::quiet_NaN()}) {
                lo[d] = x;
                emit(uint8_t(n.Intersect(lo, n.aabbMax)));
                hi[d] = x;
                emit(uint8_t(n.Intersect(n.aabbMin, hi)));
            }
        }
    }
}

int main() {
    binary<float,uint32_t>();
    binary<double,uint64_t>();
    using G = tinybvh::BVH_GPU::BVHNode;
    layout<G>({offsetof(G,lmin), offsetof(G,left), offsetof(G,lmax), offsetof(G,right),
               offsetof(G,rmin), offsetof(G,triCount), offsetof(G,rmax), offsetof(G,firstTri)});
    G g{};
    for (uint32_t count : {0u, 1u, 0x80000000u, ~0u}) {
        g.triCount = count;
        emit(uint8_t(g.isLeaf()));
    }
    using D = tinybvh::BVH_DOBB::BVHNode;
    layout<D>({offsetof(D,nodeMinPoint), offsetof(D,exponent), offsetof(D,iMask),
               offsetof(D,childBaseIndexRotation), offsetof(D,triBaseIndex), offsetof(D,meta),
               offsetof(D,qLo), offsetof(D,qHi)});
    D node{};
    for (unsigned mask=0; mask<256; ++mask) for (unsigned inner=0; inner<256; ++inner) {
        node.iMask = uint8_t(inner);
        for (int j=0; j<8; ++j)
            node.meta[j] = mask & (1u << j) ? uint8_t(1 + (inner + j) % 255) : 0;
        emit(node.OccupiedMask()); emit(node.LeafMask());
    }
}
