// Exercise the real Save/Load methods in both directions. Never dereference
// addresses from the dumped object. Load restores its own context.
#define MAXHQBINS 257
#define TINYBVH_IMPLEMENTATION
#ifndef CACHE_AVX2
#define TINYBVH_NO_SIMD
#endif
#include "tiny_bvh.h"
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>
using namespace tinybvh;
template <class Tree, class V, class I, class R>
int run(const std::string &mode, const char *path, bool read) {
    BVHContext ctx;
    ctx.malloc = [](size_t bytes, void *) { return memset(malloc64(bytes), 0, bytes); };
    Tree tree(ctx);
    tree.settings.useSIMDifavailable = false;
    tree.settings.enableThreading = mode.find("parallel") != std::string::npos;
    const bool presplit = mode.find("presplit") == 0;
    const bool sweep = mode == "presplit_sweep";
    std::vector<V> v;
    std::vector<I> idx;
    for (int i = 0; i < 19; i++) {
        using P = typename Tree::Vec3;
        for (auto p : {P(i * 2, 0, -0.0), P(i * 2 + (presplit ? 1.5 : 1), 0, 0), P(i * 2, 1, 0)})
            v.emplace_back(p);
        idx.insert(idx.end(), {I(3 * i + 1), I(3 * i + 2), I(3 * i)});
    }
    constexpr bool packed = !std::is_same_v<Tree, BVH> && !std::is_same_v<Tree, BVH_Double>;
    if constexpr (!packed)
        if (mode == "bunny" || mode == "bunny_parallel") {
            FILE *in = std::fopen("cpp-reference/testdata/bunny.bin", "rb");
            uint32_t n = 0;
            if (!in || std::fread(&n, 4, 1, in) != 1 || n != 69630)
                return 6;
            v.clear();
            for (uint32_t i = 0; i < 3 * n; i++) {
                float p[4];
                if (std::fread(p, 4, 4, in) != 4)
                    return 7;
                v.emplace_back(typename Tree::Vec3(p[0], p[1], p[2]));
            }
            std::fclose(in);
            if (read)
                tree = Tree::Load(path);
            else {
                tree.BuildHQ(v.data(), n);
                if (!tree.Save(path, true))
                    return 8;
            }
            if (tree.triCount != n || tree.idxCount != 69766)
                return 9;
            return 0;
        }
    const bool indexed = mode.find("indexed") != std::string::npos;
    const bool embedded = mode.find("external") == std::string::npos;
    auto faces = indexed ? idx.data() : nullptr;
    if (!read) {
        if constexpr (!packed) {
            if (mode.find("options") != std::string::npos) {
                tree.settings.keepSplitting = true;
                tree.settings.useFullSweep = mode.find("sweep") != std::string::npos;
                tree.settings.useHPLOC = mode == "options_hploc";
                if (mode.find("hq") != std::string::npos) {
                    tree.hqLeafPrims = 4;
                    tree.hqbvhbins = mode == "hq_options_fixed" ? 32 : 256;
                    tree.hqbvhoddeven = tree.hqbvhbins == 256;
                }
            }
        }
        if (presplit) {
            tree.settings.usePresplitting = true;
            tree.settings.presplitFactor = 1.5f;
            tree.settings.useFullSweep = sweep;
        }
        if(mode.find("weighted")!=std::string::npos){
            tree.c_trav=2.35f;
            tree.c_int=.7f;
            tree.settings.useSpatialSplits=true;
            tree.settings.binnedBVH=true;
            tree.settings.spatialSkipSmallestAxis=false;
        }
        if(mode.find("configured")==0){
            auto& s=tree.settings;
            tree.c_trav=0.75f;
            tree.c_int=2.25f;
            s.useSpatialSplits=true;
            s.binnedBVH=true;
            s.minSpatialOverlap=0.025f;
            s.spatialSkipSmallestAxis=false;
            s.presplitPostPass=false;
            s.bonsaiGridPrims=96;
            s.bonsaiPruneFactor=0.375f;
            s.bonsaiTopTree=BONSAI_TOP_CHEAPEST;
            s.keepSplitting=true;
            s.postOptimize=indexed;
            if(indexed)s.optimizeIterations=3;
            tree.hqLeafPrims=4;
            tree.hqbvhbins=13;
            tree.hqbvhoddeven=true;
        }
        if (mode == "quick_parallel") {
            if constexpr (!packed) tree.BuildQuick(v.data(), 19);
        } else if (mode.find("hq") != std::string::npos) {
            if (indexed)
                tree.BuildHQ(v.data(), faces, 19);
            else
                tree.BuildHQ(v.data(), 19);
        } else if (indexed)
            tree.Build(v.data(), faces, 19);
        else
            tree.Build(v.data(), 19);
        if constexpr (!packed) {
            if (mode.find("fit") == 0) tree.FitLeafs(mode == "fit_root" ? 32 : 4);
            if (mode == "split") tree.SplitLeafs(3);
            if (mode == "fit_compact") tree.Compact();
            if (mode == "fit_optimize") tree.Optimize(4);
        }
        if constexpr (packed) {
            if (!tree.Save(path))
                return 2;
        } else if (!tree.Save(path, embedded))
            return 2;
    } else {
        if constexpr (packed) {
            if (!tree.Load(path, 19) || tree.triCount != 19)
                return 4;
        } else {
            if (embedded)
                tree = Tree::Load(path);
            else if (!tree.Load(path, v.data(), faces, 19))
                return 3;
            if (!tree.usedNodes || tree.isIndexed() != indexed)
                return 4;
            if (presplit ? (tree.triCount <= 19 || tree.triCount != tree.idxCount ||
                            tree.isRefittable() != sweep) : tree.triCount != 19)
                return 12;
        }
        if constexpr (std::is_same_v<Tree, CWBVH8_AMD_HW>) {
            if (!tree.usedBlocks || !tree.bvh8Data)
                return 11;
        } else if constexpr (std::is_same_v<Tree, BVH4_AMD_HW>) {
            if (!tree.usedBlocks || !tree.bvh4Data)
                return 10;
        } else
            for (int i = 0; i < 19; i++) {
                using Vec = typename Tree::Vec3;
                R r(Vec(i * 2 + 0.25, 0.25, 2), Vec(0, 0, -1));
                tree.Intersect(r);
                if (r.hit.t != 2 || r.hit.prim != I(i))
                    return 5;
            }
    }
    return 0;
}
#include "support/cache_convert.h"
int main(int argc, char **argv) {
    if (argc != 5)
        return 1;
    if (std::string(argv[4]) == "convert")
        return argv[1][0] == '4' ? convert_cache<float,uint32_t>(argv[2], argv[3])
                                 : convert_cache<double,uint64_t>(argv[2], argv[3]);
    bool read = std::string(argv[4]) == "load";
    std::string mode(argv[2]);
    if (mode == "gpu4" || mode == "gpu4_weighted")
        return run<BVH4_GPU, bvhvec4, uint32_t, Ray>(mode, argv[3], read);
    if (mode == "cw" || mode == "cw_weighted")
        return run<BVH8_CWBVH, bvhvec4, uint32_t, Ray>(mode, argv[3], read);
    if (mode == "amd8" || mode == "amd8_weighted")
        return run<CWBVH8_AMD_HW, bvhvec4, uint32_t, Ray>(mode, argv[3], read);
    if (mode == "amd" || mode == "amd_weighted")
        return run<BVH4_AMD_HW, bvhvec4, uint32_t, Ray>(mode, argv[3], read);
    if (mode.find("cpu4") == 0)
        return argv[1][0] == '4' ? run<BVH4_CPU, bvhvec4, uint32_t, Ray>(mode, argv[3], read)
                                 : run<BVH4_Double, bvhdbl3, uint64_t, RayEx>(mode, argv[3], read);
    if (mode.find("cpu8") == 0)
        return argv[1][0] == '4'
                   ? run<BVH8_CPU, bvhvec4, uint32_t, Ray>(mode, argv[3], read)
                   : run<impl::BVH8_CPU<double, uint64_t>, bvhdbl3, uint64_t, RayEx>(mode, argv[3], read);
    return argv[1][0] == '4' ? run<BVH, bvhvec4, uint32_t, Ray>(argv[2], argv[3], read)
                             : run<BVH_Double, bvhdbl3, uint64_t, RayEx>(argv[2], argv[3], read);
}
