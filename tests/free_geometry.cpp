// Compare the state retained by BVH::FreeGeometry without ever tracing
// a detached tree or serializing process-specific addresses.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

template<class T> void emit(T x) {
    if (std::fwrite(&x, sizeof(T), 1, stdout) != 1) std::abort();
}

template<class F, class I> void run() {
    using B = tinybvh::impl::BVH<F,I>;
    using V = typename B::Vertex;
    using P = typename B::Vec3;
    constexpr I n = 19;
    std::vector<V> vertices;
    std::vector<I> faces;
    for (I i = 0; i < n; ++i) {
        for (P p : {P(2*i,0,0), P(2*i+1,0,0), P(2*i,1,0)}) vertices.emplace_back(p);
        for (I k = 0; k < 3; ++k) faces.push_back(3*i+k);
    }
    for (bool indexed : {false,true}) {
        B source;
        source.settings.enableThreading = false;
        source.settings.useSIMDifavailable = false;
        source.c_trav = indexed ? 1.25f : 0.75f;
        source.c_int = indexed ? 1.75f : 2.5f;
        if (indexed) source.Build(vertices.data(), faces.data(), n);
        else source.Build(vertices.data(), n);
        if (!source.Save(indexed ? "indexed" : "soup", true)) std::abort();
    }
    // Make the external winding observable through the barycentric hit.
    auto swapped = vertices;
    for (I i = 0; i < n; ++i) {
        std::swap(swapped[3*i+1], swapped[3*i+2]);
        std::swap(faces[3*i+1], faces[3*i+2]);
    }
    typename B::Slice none(nullptr,0,0);
    uint32_t maps[n];
    for (auto& word : maps) word = ~0u;
    B tree;
    tree.SetOpacityMicroMaps(maps,4);
    auto snapshot = [&] {
        emit(uint8_t(tree.verts.data != nullptr));
        emit(uint8_t(tree.ownsGeometry));
        emit(uint8_t(tree.isIndexed()));
        emit(uint8_t(tree.isRefittable())); emit(uint8_t(tree.isRebuildable()));
        emit(uint8_t(tree.mayHaveHoles())); emit(uint8_t(tree.hasOrderedNodes()));
        emit(uint8_t(tree.isOverAABBs())); emit(uint8_t(tree.isOverIndices()));
        emit(uint8_t(tree.hasOpacityMicroMaps()));
        emit(tree.c_trav); emit(tree.c_int); emit(tree.SAHCost());
        emit(tree.usedNodes); emit(tree.idxCount);
        for (I i = 0; i < tree.usedNodes; ++i) if (i != 1) {
            const auto& a = tree.bvhNode[i];
            for (int k = 0; k < 3; ++k) emit(a.aabbMin[k]);
            for (int k = 0; k < 3; ++k) emit(a.aabbMax[k]);
            emit(a.leftFirst); emit(a.triCount);
        }
        for (I i = 0; i < tree.idxCount; ++i) emit(tree.primIdx[i]);
        if (tree.verts.data) {
            tinybvh::impl::Ray<F,I> ray(P(F(2.125), F(0.25), 3), P(0,0,-1), F(7));
            emit(uint8_t(tree.IsOccluded(ray))); emit(tree.Intersect(ray));
            emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v); emit(ray.hit.prim); emit(ray.hit.inst);
        }
    };
    for (bool indexed : {false,true}) for (bool external : {false,true}) {
        const char* path = indexed ? "indexed" : "soup";
        const bool ok = !external ? tree.Load(path,none) : indexed
            ? tree.Load(path,vertices.data(),faces.data(),n)
            : tree.Load(path,swapped.data(),n);
        if (!ok || tree.ownsGeometry == external) std::abort();
        snapshot();
        const auto* nodes = tree.bvhNode;
        const auto* ids = tree.primIdx;
        for (int pass = 0; pass < 2; ++pass) {
            tree.FreeGeometry();
            if (tree.bvhNode != nodes || tree.primIdx != ids || tree.ownsGeometry) std::abort();
            if (external) {
                if (static_cast<const void*>(tree.verts.data) != (indexed ? vertices.data() : swapped.data()) ||
                    tree.vertIdx != (indexed ? faces.data() : nullptr)) std::abort();
            } else if (tree.verts.data || tree.verts.count || tree.vertIdx) std::abort();
            snapshot();
        }
        if (!tree.Load(indexed ? "soup" : "indexed",none) || !tree.ownsGeometry) std::abort();
        snapshot();
    }
}

int main(int argc, char** argv) {
    if (argc != 2) std::abort();
    if (*argv[1] == '4') run<float,uint32_t>();
    else run<double,uint64_t>();
}
