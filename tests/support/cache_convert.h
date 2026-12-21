// Exercise the static Load overloads. Always read the same BVH2 file.
template<class T> void write_value(const T& v) {
    if (fwrite(&v, sizeof(v), 1, stdout) != 1) abort();
}
template<class Tree> void convert_packed(const char *path, BVHContext ctx) {
    auto tree = Tree::Load(path, ctx);
    if (!tree.triCount || !tree.Save((std::string(path) + ".packed").c_str())) abort();
}
template<int M, class F, class I> void convert_wide(const char *path, BVHContext ctx) {
    auto tree = impl::MBVH<M,F,I>::Load(path, ctx);
    if (!tree.usedNodes) abort();
    write_value(tree.usedNodes);
    for (I i = 0; i < tree.usedNodes; ++i) {
        auto &n = tree.mbvhNode[i];
        for (int k = 0; k < 3; ++k) write_value(n.aabbMin[k]);
        write_value(n.firstTri);
        for (int k = 0; k < 3; ++k) write_value(n.aabbMax[k]);
        write_value(n.triCount);
        for (auto c : n.child) write_value(c);
        write_value(n.childCount);
    }
    for (I i = 0; i < tree.bvh.idxCount; ++i) write_value(tree.bvh.primIdx[i]);
}
template<class F, class I> int convert_cache(const std::string& layout, const char *path) {
    BVHContext ctx;
    // FitLeafs retains detached children. A later SplitLeafs can append
    // another 2*n nodes beyond the serialized capacity. Supply arena space
    // for those nodes in this 19-primitive fixture, even for double nodes.
    ctx.malloc = [](size_t bytes, void *) {
        const size_t capacity = bytes + 2 * 19 * sizeof(typename impl::BVH<F,I>::BVHNode);
        return memset(malloc64(capacity), 0, capacity);
    };
    if (layout == "cpu4") convert_packed<impl::BVH4_CPU<F,I>>(path, ctx);
    else if (layout == "cpu8") convert_packed<impl::BVH8_CPU<F,I>>(path, ctx);
    else if (layout == "wide4") convert_wide<4,F,I>(path, ctx);
    else if (layout == "wide8") convert_wide<8,F,I>(path, ctx);
    else if (layout == "gpu4") convert_packed<BVH4_GPU>(path, ctx);
    else if (layout == "amd") convert_packed<BVH4_AMD_HW>(path, ctx);
    else if (layout == "amd8") convert_packed<CWBVH8_AMD_HW>(path, ctx);
    else if (layout == "cw") convert_packed<BVH8_CWBVH>(path, ctx);
    else if (layout == "gpu") {
        auto tree = BVH_GPU::Load(path, ctx);
        for (uint32_t i = 0; i < tree.usedNodes; ++i) write_value(tree.bvhNode[i]);
        for (uint32_t i = 0; i < tree.orderedVerts.count; ++i) write_value(tree.orderedVerts[i]);
    } else return 1;
    return 0;
}
