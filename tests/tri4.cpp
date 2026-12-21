#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
using namespace tinybvh;

template<class T> void emit(const T& v) {
    if (fwrite(&v, sizeof v, 1, stdout) != 1) abort();
}

template<class F, class I> void check() {
    using Leaf = impl::BVHTri4Leaf<F,I>;
    using V = typename Leaf::Vec3;
    Leaf leaf{};
    uint32_t state = 1234567;
    auto sample = [&]() {
        state = state * 1664525u + 1013904223u;
        return F(state) / F(2147483648.) - 1;
    };
    uint32_t map[10];
    for (unsigned i=0; i<10; ++i) map[i] = 0x4fb6a371u * (1+i);
    emit(map);
    FILE *mesh = fopen("cpp-reference/testdata/suzanne.bin", "rb");
    uint32_t count;
    if (!mesh || fread(&count, 4, 1, mesh) != 1 || count<256) abort();
    for (unsigned i=0; i<1024; ++i) {
        const unsigned slot=(3*i)%4;
        V a(-0.,0.,0.), b(1,0,0), c(0,1,0);
        if (i>=4 && i<260) {
            float t[12];
            if (fread(t, sizeof t, 1, mesh)!=1) abort();
            a=V(t[0],t[1],t[2]);
            b=V(t[4],t[5],t[6])-a;
            c=V(t[8],t[9],t[10])-a;
        } else if (i>=260) {
            for (unsigned k=0;k<3;k++) a[k]=sample(), b[k]=sample(), c[k]=sample();
            if (i%17==0) b=V(0);
        }
        const I id=i%5==4 ? ~I(i) : I(slot);
        emit(a); emit(b); emit(c); emit(id);
        leaf.SetData(a,b,c,id,slot);
        if (fwrite(&leaf, sizeof(F)*40, 1, stdout)!=1) abort();
        for (int j=0;j<16;j++) {
            V d(0,-0.,-1);
            if (j>=8) for(int k=0;k<3;k++) d[k]=sample();
            V o=a+b*F(.25)+c*F(.25)-d;
            if (j==0) o=a-d;
            if (j==1) o=a+b-d;
            if (j==2) o=a+c-d;
            if (j==3) o=a;
            if (j==4) d=V(1,0,0);
            if (j==5) o=a+b+c-d;
            if (j>=12) { F u=sample(); F v=sample(); o=a+b*u+c*v-d; }
            impl::Ray<F,I> ray(o,d,F(.5));
            F tmax=j==6 ? F(1) : j==7 ? std::nextafter(F(1),F(2)) : F(4);
            emit(o); emit(d); emit(tmax);
            for (unsigned n: {0u,3u,8u}) {
                if (n && id>3) continue;
                F t,u,v;
                bool hit=leaf.Intersect(slot,ray,tmax,t,u,v,n?map:nullptr,n);
                emit(uint8_t(hit));
                if (hit) {emit(t); emit(u); emit(v);}
            }
        }
    }
    fclose(mesh);
}
int main() {check<double,uint64_t>(); check<float,uint32_t>();}
