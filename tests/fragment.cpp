#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <initializer_list>

template<class T> void emit(T x) {
    if (fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

template<class F, class I> void run() {
    using Base = tinybvh::impl::BVHBase<F,I>;
    using Fragment = typename Base::Fragment;
    using V = typename Base::Vec3;
    for (size_t x : {sizeof(Fragment), alignof(Fragment), offsetof(Fragment, bmin),
                     offsetof(Fragment, primIdx), offsetof(Fragment, bmax), offsetof(Fragment, clipped)})
        emit(uint32_t(x));
    const F inf = std::numeric_limits<F>::infinity();
    const F nan = std::numeric_limits<F>::quiet_NaN();
    const F tiny = std::numeric_limits<F>::denorm_min();
    const F values[] = {-inf, -1, -tiny, F(-0.), F(0.), tiny, 1, inf, nan};
    for (I i = 0; i < 9; ++i) for (I j = 0; j < 9; ++j) for (I k = 0; k < 9; ++k) {
        Fragment f;
        f.bmin = V(values[i], values[j], values[k]);
        f.bmax = V(values[j], values[k], values[i]);
        f.primIdx = ~I(81*i + 9*j + k);
        f.clipped = uint32_t(i) * 0x11111111u;
        for (V p : {V(values[k], values[i], values[j]), V(F(-0.), F(0.), F(-0.))}) {
            f.Extend(p);
            for (int d=0; d<3; ++d) emit(f.bmin[d]);
            emit(f.primIdx);
            for (int d=0; d<3; ++d) emit(f.bmax[d]);
            emit(f.clipped);
        }
    }
}

int main() {
    run<float,uint32_t>();
    run<double,uint64_t>();
}
