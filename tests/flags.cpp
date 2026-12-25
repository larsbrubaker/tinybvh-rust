// Sample all public BVHBase flags after each transition. The cache is
// private to this process and always written by the matching layout.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
using namespace tinybvh;

template<class T> void dump(const T& t) {
    uint32_t fields[] = {t.CacheHeader(), t.isRefittable(), t.isRebuildable(),
        t.mayHaveHoles(), t.hasOrderedNodes(), t.isOverAABBs(), t.isOverIndices(),
        t.hasOpacityMicroMaps()};
    if (fwrite(fields, sizeof(fields), 1, stdout) != 1) std::abort();
}

template<int M, class F, class I, class V>
void packed(V* v, I* faces, I n, uint32_t* maps, const char* path) {
    using Cpu = std::conditional_t<M == 4, impl::BVH4_CPU<F,I>, impl::BVH8_CPU<F,I>>;
    impl::MBVH<M,F,I> wide;
    wide.settings.enableThreading = false;
    wide.Build(v, faces, n);
    wide.SetOpacityMicroMaps(maps, 1);
    Cpu cpu;
    cpu.settings.enableThreading = false;
    cpu.ConvertFrom(wide);
    dump(cpu);
    if (!cpu.Save(path)) std::abort();
    Cpu loaded;
    if (!loaded.Load(path, n)) std::abort();
    dump(loaded);
    cpu.SetOpacityMicroMaps(nullptr, 0);
    dump(cpu);
    cpu.Refit();
    dump(cpu);
    dump(wide);
    dump(wide.bvh);
    cpu.SetOpacityMicroMaps(nullptr, 0);
    cpu.Build(v, n); // drops the external reference
    dump(cpu);
    auto layers = [&] {
        dump(cpu);
        if constexpr (M == 4) { dump(cpu.bvh4); dump(cpu.bvh4.bvh); }
        else { dump(cpu.bvh8); dump(cpu.bvh8.bvh); }
    };
    cpu.SetOpacityMicroMaps(maps, 1);
    layers();
    cpu.Refit();
    layers();
    cpu.Optimize(1,8);
    layers();
    cpu.SetOpacityMicroMaps(nullptr, 0);
    layers();
    cpu.BuildHQ(v, faces, n);
    dump(cpu);
    if (!cpu.Save(path) || !loaded.Load(path, n)) std::abort();
    dump(loaded);
}

template<class F, class I, class V> void check(const char* path) {
    for (I n : {1, 2, 37, 257, 127}) {
        std::vector<V> v(n*3);
        std::vector<I> faces(n*3);
        std::vector<uint32_t> maps(n,1);
        uint32_t seed = 77;
        for (I i=0; i<3*n; ++i) {
            faces[i] = i;
            seed = seed * 1664525 + 1013904223;
            v[i].x = F(i/3) + F(i%3==1)/2;
            v[i].y = F(i%3==2);
            v[i].z = F(seed>>24)/256;
        }
        if (n == 127) {
            auto file = std::fopen("cpp-reference/testdata/bunny.bin", "rb");
            if (!file || std::fseek(file, 4, SEEK_SET)) std::abort();
            for (auto& vertex: v) {
                float p[4];
                if (std::fread(p, sizeof(p), 1, file) != 1) std::abort();
                vertex.x = p[0]; vertex.y = p[1]; vertex.z = p[2];
            }
            std::fclose(file);
        }
        using Tree = impl::BVH<F,I>;
        Tree t;
        t.settings.enableThreading = false;
        t.Build(v.data(), faces.data(), n);
        dump(t);
        t.SetOpacityMicroMaps(maps.data(), 1);
        dump(t);
        if (!t.Save(path, true)) std::abort();
        auto loaded = Tree::Load(path);
        dump(loaded);
        impl::BVH_Verbose<F,I> verbose;
        verbose.settings.enableThreading = false;
        verbose.ConvertFrom(t);
        dump(verbose);
        verbose.mergeLeafCap = 1;
        verbose.MergeLeafs();
        dump(verbose);
        verbose.Optimize(0);
        dump(verbose);
        verbose.Optimize(1);
        dump(verbose);
        verbose.MergeLeafs();
        verbose.Compact();
        dump(verbose);
        verbose.SetOpacityMicroMaps(nullptr,0);
        dump(verbose);
        Tree copy;
        copy.ConvertFrom(verbose);
        dump(copy);
        copy.FitLeafs(8);
        dump(copy);
        copy.Compact();
        dump(copy);
        Tree hq;
        hq.BuildHQ(v.data(), n);
        dump(hq);
        impl::BVH_Verbose<F,I> spatial;
        spatial.ConvertFrom(hq);
        dump(spatial);
        packed<4,F>(v.data(),faces.data(),n,maps.data(),path);
        packed<8,F>(v.data(),faces.data(),n,maps.data(),path);
    }
}
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    check<float,uint32_t,bvhvec4>(argv[1]);
    check<double,uint64_t,bvhdbl3>(argv[1]);
}
