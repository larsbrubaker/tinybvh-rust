#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if (fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

void sample(const BVH_DOBB& b, unsigned n) {
    emit(b.CacheHeader());
    emit(uint32_t(b.isRefittable()));
    emit(uint32_t(b.isRebuildable()));
    emit(uint32_t(b.mayHaveHoles()));
    emit(uint32_t(b.hasOrderedNodes()));
    emit(uint32_t(b.isOverAABBs()));
    emit(uint32_t(b.isOverIndices()));
    emit(uint32_t(b.hasOpacityMicroMaps()));
    for (unsigned i = 0; i < n; ++i) {
        Ray ray(bvhvec3(2*i+0.25f, 0.25f, -1), bvhvec3(0,0,1));
        emit(uint32_t(b.IsOccluded(ray)));
        emit(int32_t(b.Intersect(ray)));
        emit(ray.hit.t);
        emit(ray.hit.u);
        emit(ray.hit.v);
        emit(ray.hit.prim);
    }
}

int main() {
    for (unsigned n : {3u, 37u, 257u}) {
        std::vector<bvhvec4> v(n*3);
        std::vector<unsigned> indices(n*3), maps(n);
        for (unsigned i = 0; i < n; ++i) {
            v[3*i] = bvhvec4(2*i,0,0,0);
            v[3*i+1] = bvhvec4(2*i+1,0,0,0);
            v[3*i+2] = bvhvec4(2*i,1,0,0);
            for (unsigned j = 0; j < 3; ++j) indices[3*i+j] = 3*(n-1-i)+j;
            maps[i] = (i%3 == 1) ? 1 : 0;
        }
        for (bool indexed : {false, true}) {
            BVH_DOBB direct;
            direct.settings.enableThreading = false;
            if (indexed) direct.Build(v.data(), indices.data(), n);
            else direct.Build(v.data(), n);
            sample(direct, n);
            direct.SetOpacityMicroMaps(maps.data(), 1);
            sample(direct, n);
            direct.SetOpacityMicroMaps(nullptr, 0);
            sample(direct, n);
            for (bool hq : {false, true}) {
                BVH tree;
                MBVH<8> wide;
                BVH_DOBB external;
                tree.settings.enableThreading = wide.settings.enableThreading = false;
                if (hq) {
                    if (indexed) tree.BuildHQ(v.data(), indices.data(), n);
                    else tree.BuildHQ(v.data(), n);
                } else {
                    if (indexed) tree.Build(v.data(), indices.data(), n);
                    else tree.Build(v.data(), n);
                }
                tree.SetOpacityMicroMaps(maps.data(), 1);
                tree.SplitLeafs(3);
                wide.leafPrimLimit = 3;
                wide.ConvertFrom(tree);
                BVH_DOBB unchanged;
                unchanged.ConvertFrom(wide);
                sample(unchanged, n);
                tree.SetOpacityMicroMaps(nullptr, 0);
                external.ConvertFrom(wide);
                sample(external, n);
                wide.SetOpacityMicroMaps(nullptr, 0);
                sample(external, n);
                tree.SetOpacityMicroMaps(maps.data(), 1);
                BVH_DOBB cleared;
                cleared.ConvertFrom(wide);
                sample(cleared, n);
                std::vector<uint32_t> inverse(n);
                for (unsigned i = 0; i < n; ++i) inverse[i] = 1 - maps[i];
                wide.SetOpacityMicroMaps(inverse.data(), 1);
                BVH_DOBB replaced;
                replaced.ConvertFrom(wide);
                sample(replaced, n);
                external.SetOpacityMicroMaps(nullptr, 0);
                sample(external, n);
            }
            // Probe both orientations of every microtriangle. Two words
            // per primitive make the address cross a word boundary.
            std::vector<uint32_t> pattern(2*n);
            for (unsigned i = 0; i < 2*n; ++i)
                pattern[i] = 0x51eaf51u + i * 0x9e3779b9u;
            direct.SetOpacityMicroMaps(pattern.data(), 8);
            for (unsigned p = 0; p < n; ++p)
                for (unsigned row = 0; row < 8; ++row)
                    for (unsigned slot = 0; slot <= 2*row; ++slot) {
                        float delta = (slot & 1) ? 0.75f : 0.25f;
                        float u = (row - (slot+1)/2 + delta) / 8;
                        float v = (slot/2 + delta) / 8;
                        Ray ray(bvhvec3(2*p+u, v, -1), bvhvec3(0,0,1));
                        emit(uint32_t(direct.IsOccluded(ray)));
                        emit(int32_t(direct.Intersect(ray)));
                        emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v); emit(ray.hit.prim);
                    }
        }
    }
}
