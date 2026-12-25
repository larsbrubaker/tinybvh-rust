// Test the scalar helpers with valid barycentrics and defined integer casts.
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

template<class T> void emit(T x) {
    if (std::fwrite(&x,sizeof x,1,stdout)!=1) std::abort();
}

int main() {
    using namespace tinybvh::impl;
    using F = COORD;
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
        auto point=[&](F u,F v) {
            const uint32_t idx=tinybvh_opmap_index(u,v,n);
            emit(u); emit(v); emit(idx);
            if (!words.empty()) {
                for (uint64_t p=0;p<3;++p) {
                    if (p*((n*n+31)/32)+(idx>>5)>=words.size()) std::abort();
                    emit(uint8_t(tinybvh_opmap_opaque(words.data(),n,p,idx)));
                }
            }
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
    }
}
