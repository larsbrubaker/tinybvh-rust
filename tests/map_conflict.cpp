// A destination may change its own maps at any time. Only reconversion
// compares the live source and destination addresses and resolutions.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstring>
#include <vector>
using namespace tinybvh;

template<class T, class V, class Source> void check(Source source) {
    std::vector<V> vertices(3 * 17);
    for (unsigned i = 0; i < 17; ++i) {
        for (unsigned j = 0; j < 3; ++j) vertices[3*i+j] = V(0);
        vertices[3*i].x = vertices[3*i+2].x = 2*i;
        vertices[3*i+1].x = 2*i+1;
        vertices[3*i+2].y = 1;
    }
    std::vector<uint32_t> a(34, 1), b(a);
    for (int mode = 0; mode < 6; ++mode) {
        T t;
        t.settings.enableThreading = false;
        t.Build(vertices.data(), 17);
        source(t).SetOpacityMicroMaps(a.data(), 1);
        t.SetOpacityMicroMaps(mode == 1 ? a.data() : b.data(), mode == 1 ? 2 : 1);
        if (mode == 2) t.SetOpacityMicroMaps(nullptr, 0);
        if (mode == 3) t.SetOpacityMicroMaps(a.data(), 1);
        if (mode == 4) t.SetOpacityMicroMaps(a.data()+1, 1);
        if (mode == 5) source(t).SetOpacityMicroMaps(nullptr, 0);
        uint8_t result = 0;
        try {
            t.Optimize(1, 8);
            result = t.hasOpacityMicroMaps() ? 1 : 0;
        } catch (int code) {
            result = uint8_t(code);
        }
        if (fwrite(&result, 1, 1, stdout) != 1) std::abort();
    }
}

int main() {
    tinybvh_set_fatal_error_handler([](const char* message) {
        if (!std::strstr(message, "source and target have different opacity micromaps.")) std::abort();
        throw 2;
    });
    auto binary = [](auto& t) -> auto& { return t.bvh; };
    auto four = [](auto& t) -> auto& { return t.bvh4; };
    auto eight = [](auto& t) -> auto& { return t.bvh8; };
    check<MBVH<4>, bvhvec4>(binary);
    check<MBVH<8>, bvhvec4>(binary);
    check<BVH4_CPU, bvhvec4>(four);
    check<BVH8_CPU, bvhvec4>(eight);
    check<impl::MBVH<4,double,uint64_t>, bvhdbl3>(binary);
    check<impl::MBVH<8,double,uint64_t>, bvhdbl3>(binary);
    check<impl::BVH4_CPU<double,uint64_t>, bvhdbl3>(four);
    check<impl::BVH8_CPU<double,uint64_t>, bvhdbl3>(eight);
    check<BVH_GPU, bvhvec4>(binary);
    check<BVH4_GPU, bvhvec4>(four);
    check<BVH4_AMD_HW, bvhvec4>(four);
    check<CWBVH8_AMD_HW, bvhvec4>(eight);
    check<BVH8_CWBVH, bvhvec4>(eight);
}
