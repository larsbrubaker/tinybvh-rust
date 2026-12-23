// Inspect only the two native counter fields of each saved BVH image.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>
using namespace tinybvh;

template<class T> void record(T& tree, const char* path = "image") {
    if (!tree.Save(path, true)) std::abort();
    std::ifstream in(path, std::ios::binary);
    auto field = [&](const auto& member) {
        const auto offset = reinterpret_cast<uintptr_t>(&member) - reinterpret_cast<uintptr_t>(&tree);
        in.seekg(4 + sizeof(tree.triCount) + offset);
        decltype(tree.triCount) value;
        if (!in.read(reinterpret_cast<char*>(&value), sizeof(value)) || value != member)
            std::abort();
        if (std::fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
    };
    field(tree.newNodePtr);
    field(tree.nextFrag);
}

template<class F, class I, class V> void check() {
    using Tree = impl::BVH<F,I>;
    using P = typename Tree::Vec3;
    BVHContext ctx;
    // Compact leaves spare index slots in a single-leaf spatial tree.
    ctx.malloc = [](size_t n, void*) { return std::memset(malloc64(n), 0, n); };
    Tree tree(ctx);
    tree.settings.useSIMDifavailable = false;
    tree.settings.enableThreading = false;
    std::vector<V> v;
    for (I i=0; i<37; ++i) {
        F x = i < 12 ? 0 : F(i);
        for (auto p : {P(x,0,0), P(x+F(.5),0,0), P(x,1,1)}) v.emplace_back(p);
    }
    tree.BuildHQ(v.data(),12);
    if (tree.usedNodes != 2 || tree.idxCount != 18) std::abort();
    record(tree,"root");
    auto loaded = Tree::Load("root");
    if (!loaded.usedNodes) std::abort();
    record(loaded);
    tree.BuildHQ(v.data(),37);
    tree.Compact();
    record(tree,"source");
    if (!loaded.Load("source",typename Tree::Slice{})) std::abort();
    record(loaded);
    tree.SplitLeafs(2);
    record(tree);
    tree.MergeLeafs(4);
    record(tree);
    tree.Compact();
    record(tree);
    {
        impl::BVH_Verbose<F,I> verbose;
        verbose.ConvertFrom(tree);
        verbose.SplitLeafs(1);
        verbose.Compact();
        Tree fresh;
        fresh.ConvertFrom(verbose);
        record(fresh);
        tree.ConvertFrom(verbose);
        record(tree);
    }
    tree.BuildQuick(v.data(),19);
    record(tree);
    tree.Build(v.data(),23);
    const char* path = sizeof(I) == 4 ? "binned4" : "binned8";
    record(tree,path);
    // The saved fragment counter still describes the earlier HQ build.
    auto binned = Tree::Load(path);
    if (!binned.usedNodes) std::abort();
    record(binned);
    if (!loaded.Load(path, typename Tree::Slice{})) std::abort();
    record(loaded);
    // Move transfers buffers and calls ReleaseOwnership on the old receiver.
    Tree owner(std::move(tree));
    record(owner);
    tree.Build(v.data(),17);
    record(tree);
    tree.BuildHQ(v.data(),12);
    record(tree);

    using Wide = impl::MBVH<4,F,I>;
    Wide owned(ctx);
    owned.settings.useSIMDifavailable = false;
    owned.settings.enableThreading = false;
    owned.BuildHQ(v.data(),37);
    record(owned.bvh);
    Wide moved(std::move(owned));
    owned.Build(v.data(),19);
    record(owned.bvh);
    record(moved.bvh);
    // A borrowed binary is discarded before rebuilding the receiver.
    Wide borrowed(ctx);
    borrowed.settings.useSIMDifavailable = false;
    borrowed.settings.enableThreading = false;
    borrowed.ConvertFrom(moved.bvh);
    record(borrowed.bvh);
    borrowed.Build(v.data(),23);
    record(borrowed.bvh);
    record(moved.bvh);
}
int main() {
    check<float,uint32_t,bvhvec4>();
    check<double,uint64_t,bvhdbl3>();
}
