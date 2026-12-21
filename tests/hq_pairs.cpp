// TinyBVH's two-fragment exact SAH sweep, including near-tied centroids.
// Emit all active node fields (slot 1 and node padding have no geometry).
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
using namespace tinybvh;
template<class T> void emit(T v) {
    if (fwrite(&v, sizeof(v), 1, stdout) != 1) std::abort();
}
template<class F, class I, class V> void check() {
    uint32_t seed = 0xc9ff8e36;
    auto rnd = [&] {
        seed = seed*1664525u + 1013904223u;
        return F(int(seed >> 16)-32768)/F(8192);
    };
    for (unsigned i=0; i<4096; ++i) {
        V v[6]{};
        for (auto& p : v) {
            p.x=rnd(); p.y=rnd(); p.z=rnd();
        }
        const unsigned axis=(i/16)%3;
        for (unsigned j=0; j<3; ++j) {
            switch (i%8) {
                case 0: v[3+j]=v[j]; break;
                case 1: v[j][axis]=-F(0); v[3+j][axis]=F(0); break;
                case 2: v[j][axis]=v[3+j][axis]=F(j==0); break;
                case 3: v[3+j][axis]=std::nextafter(v[j][axis],F(10)); break;
                case 4: v[j][axis]=F(10)+F(j); v[3+j][axis]=-F(10)-F(j); break;
                case 5: v[j][axis]=F(j); v[3+j][axis]=F(2-j); break;
                case 6: v[j][axis]=F(0); v[3+j][axis]=F(1e-12); break;
            }
        }
        impl::BVH<F,I> t;
        t.settings.enableThreading=t.settings.useSIMDifavailable=false;
        t.settings.keepSplitting=(i&8)!=0;
        t.BuildHQ(v,I(2));
        for (auto& p : v) for (int k=0;k<3;++k) emit(F(p[k]));
        emit(t.usedNodes);
        for (I j=0;j<t.usedNodes;++j) {
            if (j==1) continue;
            const auto& a=t.bvhNode[j];
            for(int k=0;k<3;++k) emit(F(a.aabbMin[k]));
            emit(a.leftFirst);
            for(int k=0;k<3;++k) emit(F(a.aabbMax[k]));
            emit(a.triCount);
        }
        // An unsplit root keeps its zeroed BuildHQ slack.
        emit(t.idxCount);
        for (I j=0; j<t.idxCount; ++j) emit(t.primIdx[j]);
    }
}
int main(){
    check<double,uint64_t,bvhdbl3>();
    check<float,uint32_t,bvhvec4>();
}
