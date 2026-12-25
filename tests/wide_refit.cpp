// The pinned MBVH::Refit implementation is a single reverse sweep. Snapshot
// its six bound words at every index after each edit, including signed zeros.
#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if (fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

template<class F, class I, class B, class V>
void exercise(bool indexed, bool skew = false) {
    const I n = skew ? 65539 : 32771;
    std::vector<V> vertices(3 * n);
    std::vector<I> faces(3 * n);
    for (I i = 0; i < 3 * n; i++) faces[i] = 3 * n - 1 - i;
    auto pose = [&](int phase) {
        for (I i = 0; i < n; i++) for (I k = 0; k < 3; k++) {
            auto& v = vertices[3 * i + k];
            // Sparse tail, a large coincident group and uneven sibling spans.
            const I id = skew && i < 4096 ? 0 : i;
            const F offset = skew && i % 97 == 0 ? 4096 : 0;
            const F x = F(id % 239) + F(k == 1) / 2 + offset;
            const F y = F(id / 239) + F(k == 2) / 2;
            const F z = F(id % 11) / 8;
            v.x = phase == 1 ? y - 2 * x : x;
            v.y = phase == 2 ? z - x : y;
            v.z = phase == 1 ? ((i + k) % 2 ? -F(0) : F(0)) : z;
        }
    };
    pose(0);
    B b;
    b.settings.enableThreading = b.settings.useSIMDifavailable = false;
    if (skew) b.BuildQuick(vertices.data(), n);
    else if (indexed) b.Build(vertices.data(), faces.data(), n);
    else b.Build(vertices.data(), n);
    auto run = [&](auto& wide) {
        wide.settings.enableThreading = false;
        wide.ConvertFrom(b);
        emit(uint32_t(wide.usedNodes));
        for (int phase : {1, 2, 0}) {
            pose(phase);
            wide.Refit();
            for (I i = 0; i < wide.usedNodes; i++) {
                auto& node = wide.mbvhNode[i];
                for (int k = 0; k < 3; k++) emit(node.aabbMin[k]);
                for (int k = 0; k < 3; k++) emit(node.aabbMax[k]);
            }
        }
    };
    impl::MBVH<4, F, I> four;
    impl::MBVH<8, F, I> eight;
    run(four);
    run(eight);
}

int main() {
    for (bool indexed : {false, true}) {
        exercise<float, uint32_t, BVH, bvhvec4>(indexed);
        exercise<double, uint64_t, BVH_Double, bvhdbl3>(indexed);
    }
    exercise<float, uint32_t, BVH, bvhvec4>(false, true);
    exercise<double, uint64_t, BVH_Double, bvhdbl3>(false, true);
}
