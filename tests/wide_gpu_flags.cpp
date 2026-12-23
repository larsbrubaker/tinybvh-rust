// Both programs start from the same embedded binary file. TinyBVH can
// compact its private copy, whereas Rust also supports borrowed conversion.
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
    uint32_t pool[] = {t.allocatedBlocks, t.usedBlocks};
    if (fwrite(pool, sizeof(pool), 1, stdout) != 1) std::abort();
    if constexpr (std::is_same_v<T, BVH8_CWBVH>) {
        uint32_t triangles[] = {t.allocatedTris, t.usedTriBlocks};
        if (fwrite(triangles, sizeof(triangles), 1, stdout) != 1) std::abort();
    }
}

template<class T> void roundtrip(T& t, const char *path) {
    dump(t);
    if (!t.Save(path)) std::abort();
    T loaded;
    if (!loaded.Load(path, t.triCount)) std::abort();
    dump(loaded);
    // The native host image keeps the ownership byte independently
    // of BVHBase::isRebuildable, which stays true for these layouts.
    auto ownership = [&] {
        auto file = std::fopen(path, "rb");
        if (!file || std::fseek(file, 8 + (sizeof(T) == 848 ? 832 : 824), SEEK_SET)) std::abort();
        int c = std::fgetc(file);
        if (c != 0 && c != 1) std::abort();
        std::fclose(file);
        uint32_t bit = c;
        if (fwrite(&bit, sizeof(bit), 1, stdout) != 1) std::abort();
    };
    ownership();
    if (!loaded.Save(path)) std::abort();
    ownership();
}

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    auto tree = BVH::Load(argv[1]);
    if (!tree.triCount) return 2;
    std::vector<uint32_t> maps(tree.triCount, 1);
    tree.SetOpacityMicroMaps(maps.data(), 1);
    MBVH<4> wide;
    wide.settings.minimizeMemUse = false;
    wide.ConvertFrom(tree);
    if (wide.allocatedNodes <= wide.usedNodes) return 4;
    for (bool compact : {true, false}) {
        BVH4_GPU four;
        if (compact) four.ConvertFrom(wide);
        else four.ConvertFrom(wide, false);
        roundtrip(four, argv[2]);
        if (fwrite(four.bvh4Data, 16, four.usedBlocks, stdout) != four.usedBlocks) return 3;
    }

    tree.SplitLeafs(3);
    MBVH<8> eight;
    eight.leafPrimLimit = 3;
    eight.ConvertFrom(tree, true);
    for (bool compact : {true, false}) {
        BVH8_CWBVH cw;
        if (compact) cw.ConvertFrom(eight);
        else cw.ConvertFrom(eight, false);
        roundtrip(cw, argv[2]);
        if (fwrite(cw.bvh8Data, 16, cw.usedBlocks, stdout) != cw.usedBlocks) return 3;
        if (fwrite(cw.bvh8Tris, 16, cw.usedTriBlocks, stdout) != cw.usedTriBlocks) return 3;
    }

    tree.SplitLeafs(2);
    MBVH<8> gfx;
    gfx.leafPrimLimit = 2;
    gfx.ConvertFrom(tree);
    for (bool compact : {true, false}) {
        CWBVH8_AMD_HW gfx12;
        if (compact) gfx12.ConvertFrom(gfx);
        else gfx12.ConvertFrom(gfx, false);
        roundtrip(gfx12, argv[2]);
        if (fwrite(gfx12.bvh8Data, 16, gfx12.usedBlocks, stdout) != gfx12.usedBlocks) return 3;
    }

    tree.SplitLeafs(1);
    MBVH<4> hardware;
    hardware.leafPrimLimit = 0;
    hardware.ConvertFrom(tree);
    BVH4_AMD_HW amd;
    amd.ConvertFrom(hardware);
    roundtrip(amd, argv[2]);
    if (fwrite(amd.bvh4Data, 16, amd.usedBlocks, stdout) != amd.usedBlocks) return 3;
}
