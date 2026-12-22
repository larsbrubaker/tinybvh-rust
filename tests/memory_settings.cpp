// The file argument is scratch space. Report only defined fields, never raw
// addresses, native object padding, or unused storage in a node pool.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
using namespace tinybvh;

static void word(uint32_t value) {
    if (std::fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
}

template<class T> void configure(T& t, bool discard, bool minimize) {
    t.settings.enableThreading = false;
    t.settings.discardIntermediates = discard;
    t.settings.minimizeMemUse = minimize;
}

// Save writes the four-byte cache header and triangle count before the object.
template<class T> void cache_flags(T& t, const char* path) {
    auto file = std::fopen(path, "rb");
    if (!file) std::abort();
    for (auto flag : {&t.settings.discardIntermediates, &t.settings.minimizeMemUse}) {
        auto offset = uintptr_t(flag) - uintptr_t(&t);
        if (std::fseek(file, 4 + sizeof(t.triCount) + offset, SEEK_SET)) std::abort();
        int value = std::fgetc(file);
        if (value == EOF) std::abort();
        word(value);
    }
    std::fclose(file);
}

template<int M, class F, class I, class V>
void run(const char* path) {
    using Wide = impl::MBVH<M,F,I>;
    using Cpu = std::conditional_t<M == 4, impl::BVH4_CPU<F,I>, impl::BVH8_CPU<F,I>>;
    for (I n : {1, 37, 127}) {
        std::vector<V> vertices(3*n);
        uint32_t seed = 77;
        for (I i=0; i<3*n; ++i) {
            seed = seed * 1664525 + 1013904223;
            vertices[i].x = F(i/3) + F(i%3==1)/2;
            vertices[i].y = F(i%3==2);
            vertices[i].z = F(seed>>24)/256;
        }
        if (n == 127) {
            auto file = std::fopen("cpp-reference/testdata/bunny.bin", "rb");
            if (!file || std::fseek(file, 4, SEEK_SET)) std::abort();
            for (auto& vertex : vertices) {
                float p[4];
                if (std::fread(p, sizeof(p), 1, file) != 1) std::abort();
                vertex.x = p[0]; vertex.y = p[1]; vertex.z = p[2];
            }
            std::fclose(file);
        }
        for (bool discard : {false, true}) for (bool minimize : {false, true}) {
            impl::BVH<F,I> tree;
            configure(tree, discard, minimize);
            tree.Build(vertices.data(), n);
            if (!tree.Save(path, true)) std::abort();
            cache_flags(tree, path);
            {
                Wide loaded = Wide::Load(path);
                word(loaded.usedNodes);
                word(loaded.allocatedNodes);
            }
            for (bool compact : {false, true}) {
                Wide wide;
                configure(wide, discard, minimize);
                wide.ConvertFrom(tree, compact);
                word(wide.usedNodes);
                word(wide.allocatedNodes);
            }
            for (int external : {0, 1, 2}) {
                Wide source;
                Cpu cpu;
                configure(cpu, discard, minimize);
                if (external) {
                    configure(source, external == 2 ? !discard : discard,
                              external == 2 ? !minimize : minimize);
                    source.Build(vertices.data(), n);
                    cpu.ConvertFrom(source);
                } else cpu.Build(vertices.data(), n);
                Wide& wide = [&]() -> Wide& {
                    if constexpr (M == 4) return cpu.bvh4;
                    else return cpu.bvh8;
                }();
                if (external && (source.mbvhNode != wide.mbvhNode ||
                    source.bvh.bvhNode != wide.bvh.bvhNode)) std::abort();
                auto snapshot = [&]() {
                    if (!cpu.Save(path)) std::abort();
                    cache_flags(cpu, path);
                    word(cpu.isRebuildable());
                    word(wide.mbvhNode != nullptr);
                    word(wide.bvh.bvhNode != nullptr);
                    word(wide.bvh.primIdx != nullptr);
                    word(wide.bvh.idxCount);
                    word(wide.usedNodes);
                    word(wide.allocatedNodes);
                    word(cpu.usedBlocks);
                    word(cpu.allocatedBlocks);
                };
                snapshot();
                if (external || !discard) {
                    // Maintenance may replace buffers through the embedded
                    // shallow reference. Refresh the caller's owning view.
                    const auto original = vertices;
                    if (n == 37) for (I i = 3; i < n*3; ++i) vertices[i] = vertices[i%3];
                    cpu.Refit();
                    if (external) source.ReferenceFrom(wide);
                    snapshot();
                    cpu.Optimize(1, 8);
                    if (external) source.ReferenceFrom(wide);
                    snapshot();
                    std::copy(original.begin(), original.end(), vertices.begin());
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    run<4,float,uint32_t,bvhvec4>(argv[1]);
    run<8,float,uint32_t,bvhvec4>(argv[1]);
    run<4,double,uint64_t,bvhdbl3>(argv[1]);
    run<8,double,uint64_t,bvhdbl3>(argv[1]);
}
