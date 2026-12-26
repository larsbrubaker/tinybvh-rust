// Read the actual named fields from Save, ignoring addresses and ABI padding.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
using namespace tinybvh;

void require_ok(bool ok) {
    if (!ok) std::abort();
}

template<class T> void record(T& tree, const char* path) {
    constexpr bool binary = std::is_same_v<T, BVH> || std::is_same_v<T, BVH_Double>;
    if constexpr (binary) require_ok(tree.Save(path, true));
    else require_ok(tree.Save(path));
    std::ifstream in(path, std::ios::binary);
    auto field = [&](const auto& member) {
        auto offset = reinterpret_cast<std::uintptr_t>(&member) - reinterpret_cast<std::uintptr_t>(&tree);
        in.seekg(4 + sizeof(tree.triCount) + offset);
        char bytes[sizeof(member)];
        in.read(bytes, sizeof(bytes));
        require_ok(in.good() && std::fwrite(bytes, sizeof(bytes), 1, stdout) == 1);
    };
    field(tree.opmapN);
    field(tree.threadedBuild);
    field(tree.lQuads);
    if constexpr (binary) field(tree.ownsGeometry);
}

// Pass the actual native image to the Rust reader. Only compare named
// fields on output, never the pointers in the native file.
template<class T> void alternate(T& tree) {
    tree.lQuads = !tree.lQuads;
    tree.threadedBuild = !tree.threadedBuild;
    constexpr bool binary = std::is_same_v<T, BVH> || std::is_same_v<T, BVH_Double>;
    const char* path = binary ? "alt-binary" : "alt-packed";
    if constexpr (binary) require_ok(tree.Save(path, true));
    else require_ok(tree.Save(path));
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    uint32_t size = uint32_t(in.tellg());
    std::vector<char> data(size);
    in.seekg(0);
    in.read(data.data(), size);
    require_ok(in.good() && std::fwrite(&size, sizeof(size), 1, stdout) == 1);
    require_ok(std::fwrite(data.data(), size, 1, stdout) == 1);
    auto fresh = T::Load(path);
    record(fresh, "copy");
    T replacement;
    if constexpr (binary) require_ok(replacement.Load(path, typename T::Slice{}));
    else require_ok(replacement.Load(path, 37));
    record(replacement, "copy");
    tree.lQuads = !tree.lQuads;
    tree.threadedBuild = !tree.threadedBuild;
}

template<int M, class Packed, class F, class I>
void packed(impl::BVH<F,I>& tree, uint32_t* maps) {
    impl::MBVH<M,F,I> wide;
    wide.ConvertFrom(tree);
    Packed src;
    src.ConvertFrom(wide);
    record(src, "packed");
    auto fresh = Packed::Load("packed");
    record(fresh, "copy");
    Packed dst;
    dst.SetOpacityMicroMaps(maps, 3);
    require_ok(dst.Load("packed", 37));
    record(dst, "copy");
    alternate(src);
    for (auto path : {"binary", "alt-binary"}) {
        auto converted = Packed::Load(path);
        record(converted, "copy");
    }
}

template<class F, class I, class V> void check() {
    using Tree = impl::BVH<F,I>;
    using P = typename Tree::Vec3;
    std::vector<V> vertices;
    for (int i = 0; i < 37; ++i)
        for (auto p : {P(i*2,0,0), P(i*2+1,0,0), P(i*2,1,0)})
            vertices.emplace_back(p);
    uint32_t maps[74]{};
    Tree src;
    src.settings.enableThreading = false;
    src.Build(vertices.data(), 37);
    src.SetOpacityMicroMaps(maps, 8);
    record(src, "binary");
    auto fresh = Tree::Load("binary");
    record(fresh, "copy");
    Tree dst;
    dst.SetOpacityMicroMaps(maps, 3);
    require_ok(dst.Load("binary", typename Tree::Slice{}));
    record(dst, "copy");
    require_ok(dst.Load("binary", vertices.data(), 37));
    record(dst, "copy");
    alternate(src);
    packed<4,impl::BVH4_CPU<F,I>>(src, maps);
    packed<8,impl::BVH8_CPU<F,I>>(src, maps);
    if constexpr (sizeof(I) == 4) {
        packed<4,BVH4_GPU>(src, maps);
        packed<4,BVH4_AMD_HW>(src, maps);
        packed<8,CWBVH8_AMD_HW>(src, maps);
        packed<8,BVH8_CWBVH>(src, maps);
    }
}

int main() {
    check<float,uint32_t,bvhvec4>();
    check<double,uint64_t,bvhdbl3>();
}
