// Exercise the actual overloads with the same input words on both sides.
template<int N, class V> void lanes(const V& v) {
    emit(v.x); emit(v.y);
    if constexpr (N >= 3) emit(v.z);
    if constexpr (N == 4) emit(v.w);
}

template<int N, class V, class F> void operators(V a, V b, F s) {
    using namespace tinybvh;
    lanes<N>(-a);
    lanes<N>(a+b);
    lanes<N>(a-b);
    lanes<N>(a*b);
    lanes<N>(a*s);
    lanes<N>(s*a);
    lanes<N>(s/a);
    V t = a;
    t += b;
    lanes<N>(t);
    if constexpr (N == 3) {
        lanes<N>(b/a);
        a *= s;
        lanes<N>(a);
    }
}

template<class F, class V> void arithmetic() {
    using namespace tinybvh;
    // Fused evaluation retains the low product bits after cancellation.
    volatile F p = F(1) + std::numeric_limits<F>::epsilon();
    volatile F q = F(1) - std::numeric_limits<F>::epsilon();
    emit(uint8_t(tinybvh_fma(p,q,F(-1)) != 0));
    uint32_t seed = 0x6312ac37;
    auto sample = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return F(int64_t(seed) - 2147483648LL) / F(67108863);
    };
    for (int i=0; i<4096; ++i) {
        F a[4], b[4];
        for (int j=0;j<4;++j) { a[j]=sample(); b[j]=sample(); }
        F s=sample();
        if (i==0) { a[0]=p; b[0]=q; s=-1; }
        if (i==1) { a[0]=-F(0); a[1]=0; a[2]=-F(0); a[3]=0; s=-3; }
        if (i==2) { a[0]=std::numeric_limits<F>::denorm_min(); a[1]=-a[0]; s=3; }
        if (i==3) { a[0]=std::numeric_limits<F>::max(); b[0]=-2; s=2; }
        if (i==4) { s=-F(0); b[1]=-F(0); }
        for (F x : a) emit(x);
        for (F x : b) emit(x);
        emit(s);
        emit(tinybvh_fma(a[0],b[0],s));
        const V u(a[0],a[1],a[2]), v(b[0],b[1],b[2]);
        operators<3>(u,v,s);
        if constexpr (std::is_same_v<F,float>) {
            operators<2>(bvhvec2(a[0],a[1]),bvhvec2(b[0],b[1]),s);
            bvhvec4 x(a[0],a[1],a[2],a[3]), y(b[0],b[1],b[2],b[3]);
            operators<4>(x,y,s);
            // W can be an opaque triangle ID. Arithmetic on it would lose bits.
            x.w=tinybvh_as_float(i==0 ? 0x80000000u : i==1 ? 0xffc01234u : seed);
            emit(x.w);
            lanes<4>(x+v);
        }
    }
}
