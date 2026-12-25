// Test namespace helpers through the consumer header without linking a BVH.
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

template<class T> void emit(T x) {
    if (std::fwrite(&x,sizeof x,1,stdout) != 1) std::abort();
}

template<class F, class I> void check() {
    using namespace tinybvh;
    using R = impl::Ray<F,I>;
    using V = typename R::Vec3;
    const F tiny = std::numeric_limits<F>::denorm_min();
    const F inf = std::numeric_limits<F>::infinity();
    const F components[] = {-F(1),-tiny,-F(0),F(0),tiny,F(1)};
    auto vector = [](V v) { emit(v.x); emit(v.y); emit(v.z); };
    for (F x : components) for (F y : components) for (F z : components) {
        const V d(x,y,z);
        vector(tinybvh_safercp(d));
        vector(tinybvh_rcp(d));
        vector(tinybvh_normalize(d));
        for (int i=-2; i<=2; ++i) for (int j=-2; j<=2; ++j) for (int k=-2; k<=2; ++k) {
            const V o{F(i),F(j),F(k)};
            for (int box=0; box<3; ++box) {
                // Solid cube, planar box with opposite zero signs, single point.
                const V lo = box==0 ? V(-1) : box==1 ? V(-1,-F(0),-1) : V(-F(0));
                const V hi = box==0 ? V(1) : box==1 ? V(1,F(0),1) : V(F(0));
                R ray(o,d);
                const F t = tinybvh_intersect_aabb(ray,lo,hi);
                emit(t);
                for (F limit : {std::nextafter(t,-inf), t, std::nextafter(t,inf)}) {
                    ray.hit.t = limit;
                    emit(tinybvh_intersect_aabb(ray,lo,hi));
                }
            }
        }
    }
}

#include "support/free_vectors.h"
#include "support/free_operators.h"
#include "support/free_lanes.h"

int main() {
    using namespace tinybvh;
    check<float,uint32_t>();
    check<double,uint64_t>();
    vectors<double,bvhdbl3,bvhdblmat4>();
    vectors<float,bvhvec3,bvhmat4>();
    integer_helpers<int32_t>();
    integer_helpers<uint32_t>();
    integer_helpers<uint64_t>();
    arithmetic<double,bvhdbl3>();
    arithmetic<float,bvhvec3>();
    raw_lanes();
}
