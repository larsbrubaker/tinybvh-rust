// Only inline Ray::SetHitPrim is needed. Leave the full implementation
// out so every supported field width can be checked in the regular suite.
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <initializer_list>

template<class F, class I> void check() {
    tinybvh::impl::Ray<F,I> r;
    for(I inst:{I(0),I(1),I(0x55555555),I(-1)})
        for(I prim:{I(0),I(1),I(0xaaaaaaaa),I(-1)}) {
            r.instIdx=inst<<tinybvh::impl::bvh_inst_shift<I>;
            r.SetHitPrim(prim);
            std::fwrite(&r.hit.prim,sizeof(I),1,stdout);
            if constexpr(!tinybvh::impl::bvh_packed_inst<I>)
                std::fwrite(&r.hit.inst,sizeof(I),1,stdout);
        }
}
int main(){
    check<float,uint32_t>();
    check<double,uint64_t>();
    return std::ferror(stdout);
}
