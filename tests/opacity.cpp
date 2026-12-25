// Test scalar and native helpers with valid barycentrics and defined integer casts.
#ifdef NATIVE_LANES
#define TINYBVH_IMPLEMENTATION
#else
#define TINYBVH_NO_SIMD
#endif
#include "tiny_bvh.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

template<class T> void emit(T x) {
    if (std::fwrite(&x,sizeof x,1,stdout)!=1) std::abort();
}

#ifdef NATIVE_LANES
static void four(const COORD* u, const COORD* v, uint32_t n) {
    using namespace tinybvh;
    uint32_t idx[4];
#if defined(BVH_USENEON) && defined(WIDE_LANES)
    tinybvh_opmap_idx4(vld1q_f64(u),vld1q_f64(u+2),vld1q_f64(v),vld1q_f64(v+2),n,idx);
#elif defined(BVH_USENEON)
    tinybvh_opmap_idx4(vld1q_f32(u),vld1q_f32(v),n,idx);
#elif defined(BVH_USEAVX2) && defined(WIDE_LANES)
    tinybvh_opmap_idx4(_mm256_loadu_pd(u),_mm256_loadu_pd(v),n,idx);
#elif defined(BVH_USESSE) && !defined(WIDE_LANES)
    tinybvh_opmap_idx4(_mm_loadu_ps(u),_mm_loadu_ps(v),n,idx);
#else
#error Missing SIMD opacity implementation
#endif
    for (auto i : idx) emit(i);
}
#endif

int main() {
    using namespace tinybvh::impl;
    using F = COORD;
#if defined(NATIVE_LANES) && defined(BVH_USEAVX2) && !defined(WIDE_LANES)
    // AVX2 BVH8 can accept the unscaled numerators before a reciprocal
    // overflows. Check the index only, never gather from a short map.
    volatile F zero=0, one=1;
    F inf=one/zero, nan=zero/zero;
    const F u[4]={inf,nan,inf,nan}, v[4]={inf,nan,nan,inf};
    for (uint32_t n : {1u,8u,46340u}) four(u,v,n);
#endif
    for (uint32_t n=1;n<=46340;++n) {
        // Store padding for the last primitive. Indexing a shared edge
        // can select bits after the nominal n*n microtriangles.
        std::vector<uint32_t> words;
        if (n<=256) {
            const size_t stride=(n*n+31)/32;
            words.resize(3*stride+(2*n+32)/32);
            uint32_t seed=0x7ab7c041;
            for (auto& w : words) {
                seed=seed*1664525u+1013904223u;
                w=seed;
            }
        }
#ifdef NATIVE_LANES
        F us[4], vs[4];
        int used=0;
#endif
        auto point=[&](F u,F v) {
            const uint32_t idx=tinybvh_opmap_index(u,v,n);
            emit(u); emit(v); emit(idx);
            if (!words.empty()) {
                for (uint64_t p=0;p<3;++p) {
                    if (p*((n*n+31)/32)+(idx>>5)>=words.size()) std::abort();
                    emit(uint8_t(tinybvh_opmap_opaque(words.data(),n,p,idx)));
                }
            }
#ifdef NATIVE_LANES
            us[used]=u; vs[used]=v;
            if (++used==4) { four(us,vs,n); used=0; }
#endif
        };
        point(0,0); point(0,1); point(1,0); point(F(.5),F(.5));
        const F edge=F(n/2)/F(n);
        point(edge,0);
        point(std::nextafter(edge,F(0)),0);
        point(std::nextafter(edge,F(1)),0);
        point(F(.125),std::nextafter(F(.875),F(0)));
        if (n<=256) {
            for (uint32_t row=0;row<n;++row) for (uint32_t v=0;v<=row;++v) {
                // Visit both orientations at their centroids for small maps.
                if (n>32 && v!=0 && v!=row && v!=row/2) continue;
                point((F(row-v)+F(1)/3)/n,(F(v)+F(1)/3)/n);
                if (row+1<n) point((F(row-v)+F(2)/3)/n,(F(v)+F(2)/3)/n);
            }
        }
#ifdef NATIVE_LANES
        if (used) {
            for (int j=used;j<4;++j) { us[j]=us[0]; vs[j]=vs[0]; }
            four(us,vs,n);
        }
#endif
    }
}
