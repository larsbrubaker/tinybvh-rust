// Capture the flags of the pinned MBVH after collapse and static Load.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
using namespace tinybvh;

template<class T> void dump(const T& t) {
    uint32_t fields[] = {t.CacheHeader(), t.isRefittable(), t.isRebuildable(),
        t.mayHaveHoles(), t.hasOrderedNodes(), t.isOverAABBs(), t.isOverIndices(),
        t.hasOpacityMicroMaps()};
    if (fwrite(fields, sizeof fields, 1, stdout) != 1) std::abort();
}

// Bonsai isn't available for double. Swap two sibling pairs and redirect
// their incoming links to exercise unordered input on both scalar ABIs.
template<class F, class I> struct Fixture : impl::BVH<F,I> {
    void reorder() {
        auto nodes = this->bvhNode;
        const I last = this->usedNodes - 2;
        if (last <= 4 || nodes[2].isLeaf()) std::abort();
        for (I i = 0; i < this->usedNodes; ++i) {
            if (i == 1 || nodes[i].isLeaf()) continue;
            auto& link = nodes[i].leftFirst;
            if (link == 2) link = last;
            else if (link == last) link = 2;
        }
        std::swap(nodes[2], nodes[last]);
        std::swap(nodes[3], nodes[last+1]);
        this->orderedNodes = false;
    }
};

template<int M, class F, class I, class V> void check(const char* path) {
    using Wide = impl::MBVH<M,F,I>;
    constexpr I n = 37;
    std::vector<V> vertices(3*n);
    std::vector<I> faces(3*n);
    std::vector<uint32_t> maps(n, 1);
    for (I i=0; i<3*n; ++i) {
        vertices[i].x = F(i/3) + F(i%3==1)/2;
        vertices[i].y = F(i%3==2);
        vertices[i].z = 0;
        if constexpr (sizeof(F)==4) vertices[i].w = 0;
        faces[i] = i;
    }
    Wide singleton;
    singleton.Build(vertices.data(), 1);
    dump(singleton);
    Wide spatial;
    spatial.BuildHQ(vertices.data(), n);
    dump(spatial);

    Fixture<F,I> tree;
    tree.settings.enableThreading = false;
    tree.Build(vertices.data(), faces.data(), n);
    tree.reorder();
    dump(tree);
    tree.SetOpacityMicroMaps(maps.data(), 1);
    // Save omits the process-local opacity map. The loaded source must
    // match the original's flags before the maps were attached.
    if (!tree.Save(path, true)) std::abort();
    Wide external;
    external.ConvertFrom(tree);
    dump(external);
    dump(tree); // ConvertFrom compacted the externally owned source in place.
    auto loaded = Wide::Load(path);
    dump(loaded);
}
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    check<4,float,uint32_t,bvhvec4>(argv[1]);
    check<8,float,uint32_t,bvhvec4>(argv[1]);
    check<4,double,uint64_t,bvhdbl3>(argv[2]);
    check<8,double,uint64_t,bvhdbl3>(argv[2]);
}
