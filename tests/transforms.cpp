// Exercise Update and InvertTransform independently of traversal and builders.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
using namespace tinybvh;

template<class F, class I> void records() {
    using Inst = impl::BLASInstance<F, I>;
    using V = typename Inst::Vec3;
    impl::BVH<F,I> tree;
    tree.aabbMin = V(-2,-3,-4);
    tree.aabbMax = V(3,4,5);
    uint32_t state = 0x192;
    Inst instance;
    for (unsigned i=0; i<1024; ++i) {
        auto& m=instance.transform;
        for (int j=0; j<16; ++j) {
            state=state*1664525u+1013904223u;
            m[j]=(F(state)/F(2147483648.)-1)*F(j<12 ? 2 : .03125);
        }
        m[15]=1;
        if (i%2==0) m[12]=m[13]=m[14]=0;
        if (i%8==0) for(int j=4;j<8;++j) m[j]=0; // singular
        if (i%8==1) m[0]=F(1)+F(0x1p-41); // preserve low double bits
        instance.blasIdx=~I(i);
        instance.mask=state;
        instance.Update(&tree);
        static_assert(offsetof(Inst,mask)==39*sizeof(F));
        if (fwrite(&instance,39*sizeof(F)+4,1,stdout)!=1) std::abort();
        if (i%8==0) continue; // only compare the adjugate and bounds for singular inputs
        const auto p=tinybvh_transform_point(V(8,-2,3),instance.invTransform);
        const auto d=tinybvh_transform_vector(V(-.5,0,1),instance.invTransform);
        for(F x:{p.x,p.y,p.z,d.x,d.y,d.z})
            if(fwrite(&x,sizeof(F),1,stdout)!=1) std::abort();
    }
}
int main(){
    records<double,uint64_t>();
    records<float,uint32_t>();
}
