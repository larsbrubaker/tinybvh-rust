// BVHBase::threadedBuild is persistent state, separate from enableThreading.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template<class T> void record(T& b, bool embed=false) {
    if (!b.Save("image", embed)) std::abort();
    std::ifstream in("image",std::ios::binary);
    auto offset = reinterpret_cast<const char*>(&b.threadedBuild) - reinterpret_cast<const char*>(&b);
    in.seekg(4 + sizeof(b.triCount) + offset);
    if (in.get() != int(b.threadedBuild)) std::abort();
    std::putchar(b.threadedBuild);
}

template<class F, class I, class V> void check() {
    using T = impl::BVH<F,I>;
    using P = typename T::Vec3;
    std::vector<V> vertices;
    for (int i=0; i<50000; i++) {
        F x = i%223, y = i/223;
        for (auto p : {P(x,y,0), P(x+F(.5),y,0), P(x,y+F(.5),0)}) vertices.emplace_back(p);
    }
    for (I n : {19,49999,50000}) for (int method=0; method<5; method++) for (bool enabled : {false,true}) {
        T b;
        auto& s = b.settings;
        s.useSIMDifavailable = false;
        s.enableThreading = enabled;
        s.useFullSweep = method == 2;
        s.useHPLOC = method == 3;
        s.useSpatialSplits = method == 4;
        if (method == 0) b.BuildQuick(vertices.data(),n);
        else b.Build(vertices.data(),n);
        record(b,n==19);
        if (n != 19) continue;
        auto copy = T::Load("image");
        record(copy);
        impl::BVH_Verbose<F,I> verbose;
        verbose.ConvertFrom(b);
        T fresh;
        fresh.ConvertFrom(verbose);
        record(fresh);
        b.ConvertFrom(verbose);
        record(b);
        b.BuildQuick(vertices.data(),n);
        record(b);
    }
    // A singleton full sweep returns before UseThreads, preserving the
    // receiver's previous value, including the default on a fresh tree.
    for (bool firstBuild : {false,true}) {
        T tree;
        tree.settings.useSIMDifavailable=false;
        tree.settings.enableThreading=false;
        if (!firstBuild) tree.Build(vertices.data(),19);
        tree.settings.useFullSweep=true;
        tree.Build(vertices.data(),1);
        record(tree);
    }
    BVHContext serial;
    serial.spawn=nullptr;
    serial.barrier=nullptr;
    serial.parallel_for=nullptr;
    T noJobs(serial);
    noJobs.settings.useSIMDifavailable=false;
    noJobs.Build(vertices.data(),50000);
    record(noJobs);
}
int main() {
    check<float,uint32_t,bvhvec4>();
    check<double,uint64_t,bvhdbl3>();
}
