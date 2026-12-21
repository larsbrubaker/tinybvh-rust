#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>

template<class T> void emit(T x) {
    if (fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

template<int M, class F, class I> void run() {
    using Tree = tinybvh::impl::MBVH<M,F,I>;
    using Vertex = typename Tree::Vertex;
    for (unsigned mode = 0; mode < 8; ++mode) {
        const bool indexed = mode & 1, strided = mode & 2, hq = mode & 4;
        for (I n : {1, 17, 257, 2048}) {
            const I step = strided ? 2 : 1;
            std::vector<Vertex> v(3 * n * step);
            std::vector<I> ids(3 * n);
            auto file = fopen("cpp-reference/testdata/suzanne.bin", "rb");
            uint32_t count;
            if (!file || fread(&count, 4, 1, file) != 1 || count < n) std::abort();
            uint32_t seed = 1027;
            auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return F(seed >> 16) / 65536; };
            for (I j = 0; j < 3 * n; ++j) {
                float p[4];
                if (fread(p, 4, 4, file) != 4) std::abort();
                auto &a = v[j * step];
                a.x = p[0]; a.y = p[1]; a.z = p[2];
                if (n == 17) { a.x = F(j%3 == 1); a.y = F(j%3 == 2); a.z = j%2 ? F(-0.) : F(0.); }
                if (n == 257) { a.x = rnd(); a.y = rnd(); a.z = rnd(); }
                ids[j] = (j + 1) % (3 * n);
            }
            fclose(file);
            Tree tree;
            tree.c_int = 0.875f;
            tree.c_trav = 1.25f;
            tree.settings.enableThreading = false;
            tree.settings.useSIMDifavailable = false;
            tree.leafPrimLimit = n == 257 ? 4 : 0;
            tree.lQuads = n == 257;
            typename Tree::Slice slice(v.data(), 3*n, step*sizeof(Vertex));
            if (hq) {
                if (strided && indexed) tree.BuildHQ(slice, ids.data(), n);
                else if (strided) tree.BuildHQ(slice);
                else if (indexed) tree.BuildHQ(v.data(), ids.data(), n);
                else tree.BuildHQ(v.data(), n);
            } else {
                if (strided && indexed) tree.Build(slice, ids.data(), n);
                else if (strided) tree.Build(slice);
                else if (indexed) tree.Build(v.data(), ids.data(), n);
                else tree.Build(v.data(), n);
            }
            auto snapshot = [&]() {
                emit(tree.usedNodes); emit(tree.LeafCount()); emit(tree.SAHCost());
                for (I i = 0; i < tree.usedNodes; ++i) {
                    auto &a = tree.mbvhNode[i];
                    for (int k=0; k<3; ++k) emit(a.aabbMin[k]);
                    for (int k=0; k<3; ++k) emit(a.aabbMax[k]);
                    emit(a.firstTri); emit(a.triCount); emit(a.childCount);
                    for (unsigned k=0; k<a.childCount; ++k) emit(a.child[k]);
                }
                emit(tree.bvh.idxCount);
                for (I i=0; i<tree.bvh.idxCount; ++i) emit(tree.bvh.primIdx[i]);
            };
            snapshot();
            if (n > 17) { tree.Optimize(2, 3); snapshot(); }
            for (I j=0; j<3*n; ++j) {
                auto &a = v[j * step];
                a.z = a.x - a.y * F(2);
            }
            tree.Refit(); snapshot();
            if (n > 17) { tree.Optimize(1, 2); snapshot(); }
        }
    }
}
int main() {
    run<4,double,uint64_t>(); run<8,double,uint64_t>();
    run<4,float,uint32_t>(); run<8,float,uint32_t>();
}
