// Stage three still calls the public no-argument overload from TinyBVH
// 1.8.0 (7fa29109, tiny_bvh.h:3474). Its replacement is private and has
// different semantics. Keep the original arithmetic and pre-order walk.
static void legacyCombine(BVH& bvh, uint32_t index=0) {
    auto& node = bvh.bvhNode[index];
    if (node.isLeaf()) return;
    auto& left = bvh.bvhNode[node.leftFirst];
    auto& right = bvh.bvhNode[node.leftFirst + 1];
    if (left.isLeaf() && right.isLeaf()) {
        int combinedCount = left.triCount + right.triCount;
        float rAnode = 1.0f / tinybvh_halfarea(node.aabbMax - node.aabbMin);
        float Cnode = bvh.c_int * combinedCount;
        float Cleft = bvh.c_int * left.triCount * tinybvh_halfarea(left.aabbMax - left.aabbMin) * rAnode;
        float Cright = bvh.c_int * right.triCount * tinybvh_halfarea(right.aabbMax - right.aabbMin) * rAnode;
        float Csplit = Cleft + Cright + bvh.c_trav;
        if (Cnode < Csplit && right.leftFirst == left.leftFirst + left.triCount)
            node.leftFirst = left.leftFirst, node.triCount = combinedCount;
        return;
    }
    legacyCombine(bvh, node.leftFirst);
    legacyCombine(bvh, node.leftFirst+1);
}

// The pinned testdata has no .hploc files. Export a real H-PLOC tree
// using the optimizer's 64-byte verbose format and identity primitive IDs.
static void hplocInput(BVH& bvh, const char* path) {
    static_assert(sizeof(BVH_Verbose::BVHNode)==64);
    {
        BVH source;
        source.settings.useHPLOC=true;
        source.Build(tris, triCount);
        BVH_Verbose v(source);
        for (unsigned i=0;i<v.usedNodes;i++) {
            auto& n=v.bvhNode[i];
            if (!n.isLeaf()) continue;
            if (n.triCount!=1) std::abort();
            n.firstTri=v.primIdx[n.firstTri];
        }
        std::ofstream out(path,std::ios::binary);
        out.write((char*)&source.aabbMin,12);
        out.write((char*)&source.aabbMax,12);
        out.write((char*)&v.usedNodes,4);
        out.write((char*)v.bvhNode,64*v.usedNodes);
        if (!out) std::abort();
    }
    bvh.Build(tris,triCount);
    BVH_Verbose verbose(bvh);
    std::ifstream in(path,std::ios::binary);
    in.seekg(24);
    unsigned count;
    in.read((char*)&count,4);
    if (!in || count>verbose.allocatedNodes) std::abort();
    in.read((char*)verbose.bvhNode,64*count);
    if (!in) std::abort();
    verbose.usedNodes=count;
    for (int i=0;i<triCount;i++) verbose.primIdx[i]=i;
    verbose.SortIndices();
    bvh.ConvertFrom(verbose);
    legacyCombine(bvh);
    legacyCombine(bvh);
    verbose.Refit();
}
