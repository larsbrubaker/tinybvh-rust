// Compare named components. No padding, object representations or pointers.
#include <type_traits>
template<class V> void emit3(V v) { emit(v.x); emit(v.y); emit(v.z); }
static void emit4(tinybvh::bvhvec4 v) { emit3(v); emit(v.w); }

template<class F, class V, class M> void vectors() {
    using namespace tinybvh;
    using L = std::numeric_limits<F>;
    const F inf = L::infinity(), nan = L::quiet_NaN();
    const F values[] = {-inf, -F(4), -F(1), -L::denorm_min(), -F(0), F(0),
                        L::denorm_min(), F(1), F(4), inf, nan, -nan};
    for (F x : values) for (F y : values) for (F z : values) {
        // Transmit NaN encodings chosen by this compiler rather than
        // assuming a particular sign or payload for quiet_NaN().
        const V a(x,y,z), b(y,z,x);
        emit3(a);
        emit(tinybvh_maxdim(a));
        emit(tinybvh_min(x,y)); emit(tinybvh_max(x,y));
        emit(tinybvh_clamp(x,y,z));
        emit3(tinybvh_min(a,b)); emit3(tinybvh_max(a,b));
        emit(uint8_t(tinybvh_isfinite(x))); emit(uint8_t(tinybvh_isnan(x)));
    }
    const F far = sizeof(F)==4 ? F(BVH_FAR) : F(BVH_DBL_FAR);
    for (F x : {-inf, std::nextafter(-far,-inf), -far, std::nextafter(-far,inf),
                -F(0), F(0), F(2)}) emit(tinybvh_halfarea(V(x,2,3)));

    uint32_t seed = 0x71a4eda3u;
    auto sample = [&](){
        seed = seed*1664525u+1013904223u;
        return (F(seed)/F(2147483648.)-F(1))*F(11.125);
    };
    for (int i=0; i<4096; ++i) {
        V a,b;
        M m;
        for (int k=0;k<3;++k) { a[k]=sample(); b[k]=sample(); }
        for (int k=0;k<16;++k) m[k]=sample();
        if (i%8!=7) {
            m[12]=m[13]=m[14]=F(0);
            m[15]=F(1);
            switch(i%8) {
            case 0: m=M{}; a=V(-F(0),F(0),-F(0)); break;
            case 1: m[15]=std::nextafter(F(1),F(0)); break;
            case 2: m[15]=std::nextafter(F(1),inf); break;
            case 3: m[15]=-F(3); break;
            case 4: case 5:
                // Nonzero numerators make signed zero divisors unambiguous.
                a=V(1,2,3); m=M{};
                m[12]=m[13]=m[14]=m[15]=i%8==4 ? F(0) : -F(0);
                break;
            }
        }
        emit3(a); emit3(b);
        for (int k=0;k<16;++k) emit(m[k]);
        emit(tinybvh_dot(a,b)); emit3(tinybvh_cross(a,b));
        emit(tinybvh_length(a)); emit3(tinybvh_normalize(a));
        emit(tinybvh_halfarea(a)); emit(tinybvh_maxdim(a));
        emit(tinybvh_sqrf(a.x)); emit(tinybvh_round(a.x));
        emit3(tinybvh_transform_point(a,m)); emit3(tinybvh_transform_vector(a,m));
        if constexpr (std::is_same_v<F,double>) {
            emit3(tinybvh_transform_point(a,m.cell)); emit3(tinybvh_transform_vector(a,m.cell));
        } else {
            emit(tinybvh_dot(bvhvec2(a.x,a.y),bvhvec2(b.x,b.y)));
            const bvhvec4 u(a.x,a.y,a.z,m[3]), v(b.x,b.y,b.z,m[7]);
            emit(tinybvh_dot(u,v)); emit4(tinybvh_min(u,v)); emit4(tinybvh_max(u,v));
        }
    }
}

template<class T> void integer_helpers() {
    const T values[] = {std::numeric_limits<T>::min(), T(0), T(1), T(-1), std::numeric_limits<T>::max()};
    for (T a : values) for (T b : values) {
        emit(tinybvh::tinybvh_min(a,b));
        emit(tinybvh::tinybvh_max(a,b));
        if constexpr (std::is_same_v<T,int32_t>)
            for (T x : values) emit(tinybvh::tinybvh_clamp(x,a,b));
    }
}
