// Compare specialization of the upstream bundle length, including the last packet.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
using namespace tinybvh;

template<class T> void emit(T value) {
    if (fwrite(&value,sizeof(value),1,stdout)!=1) std::abort();
}

template<class F,class I> void run() {
    using B = impl::BVH<F,I>;
    using P = typename B::Vec3;
    using R = typename B::Ray;
    constexpr int N = TINYBVH_BUNDLE_RAYS;
    typename B::Vertex vertices[36]{};
    for (int i=0; i<36; i++) {
        vertices[i].x = F(i/3%4 * 2 + (i%3==1));
        vertices[i].y = F(i/12 * 2 + (i%3==2));
        vertices[i].z = 0;
    }
    impl::BVH4_CPU<F,I> cpu;
    cpu.settings.useSIMDifavailable=false;
    cpu.Build(vertices,12);
    impl::BVHBase<F,I>* list[] = {&cpu};
    impl::BLASInstance<F,I> objects[3];
    for (int i=0;i<3;i++) {
        objects[i].blasIdx=0;
        objects[i].transform[3]=F(i*8);
    }
    B top;
    top.Build(objects,3,list,1);
    uint32_t opacity[12]{};
    for (unsigned i=0;i<12;++i) opacity[i]=(i%3==0)?0u:0xffffu;
    auto check=[&](auto& tree, bool translated) {
        for (int batch=0; batch<16; batch++) {
#ifdef _DEBUG
            // Opacity forces AVX2 BVH4 packets down the per-ray path,
            // including coherent packets inside a TLAS.
            cpu.SetOpacityMicroMaps(batch>=12?opacity:nullptr,batch>=12?4:0);
#endif
            R rays[N];
            bool blocked[N]{};
            for (int i=0; i<N; i++) {
                int oct=batch<8?batch:batch==8?i%8:(i/8+batch)%8;
                F dx=oct&1?F(.0625):F(-.0625);
                F dy=oct&2?F(.03125):F(-.03125);
                F dz=oct&4?F(1):F(-1);
                F x=F(i%4*2)+F(.25)+(translated?F((i/8)%3*8):F(0));
                F y=F(i/4%3*2)+F(.25);
                if (batch>=10 && i<N-8) x+=100;
                rays[i]=R(P(x,y,-dz),P(dx,dy,dz),i%7?F(8):F(.5));
                auto& h=rays[i].hit;
                h.u=F(.75); h.v=F(.125); h.prim=111; h.inst=222;
            }
            emit(tree.IsOccludedBundle(rays,blocked));
            emit(tree.IntersectBundle(rays));
            for (int i=0;i<N;i++) {
                const auto& h=rays[i].hit;
                emit(uint8_t(blocked[i]));
                emit(h.t);emit(h.u);emit(h.v);emit(h.prim);emit(h.inst);
            }
        }
    };
    check(cpu,false);
    check(top,true);
}

int main() {
    run<float,uint32_t>();
    run<double,uint64_t>();
}
