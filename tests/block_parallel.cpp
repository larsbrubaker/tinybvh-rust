// Call the public helper directly. BlockLayout would silently retry
// serially when the requested number of tasks makes the frontier too narrow.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template<class T> void emit(const T* p, size_t n) {
    if(std::fwrite(p,sizeof(T),n,stdout)!=n) std::abort();
}

template<int M,class F,class I,class V> void run() {
    for(I n:{1,37,513,4097}) {
        std::vector<V> v(3*n);
        for(I i=0;i<n;i++) for(int j=0;j<3;j++) {
            V& p=v[3*i+j];
            p.x=F(i%64)+F(j==1)/2;
            p.y=F(i/64)+F(j==2)/2;
            p.z=F(i%5)/4;
        }
        impl::BVH<F,I> binary;
        binary.settings.enableThreading=false;
        binary.BuildQuick(v.data(),n);
        impl::MBVH<M,F,I> wide;
        wide.ConvertFrom(binary);
        emit(&wide.usedNodes,1);
        for(unsigned tasks:{0u,1u,2u,7u,512u}) {
            std::vector<uint32_t> blocks(wide.usedNodes+1,91),base(wide.usedNodes+1,92);
            std::vector<I> order(wide.usedNodes+1,93);
            I count=wide.BlockLayoutParallel(tasks,5,3,blocks.data(),base.data(),order.data());
            emit(&count,1);
            emit(blocks.data(),blocks.size());
            emit(base.data(),base.size());
            emit(order.data(),order.size());
        }
    }
}
int main() {
    run<4,float,uint32_t,bvhvec4>();run<8,float,uint32_t,bvhvec4>();
    run<4,double,uint64_t,bvhdbl3>();run<8,double,uint64_t,bvhdbl3>();
}
