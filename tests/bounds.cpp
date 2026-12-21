#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <vector>
#include <cstdio>
using namespace tinybvh;
template <class T> void emit(const T &value) {
    if (fwrite(&value, sizeof(T), 1, stdout) != 1)
        std::abort();
}
template <class F, class V, class B> void compare() {
    using I = decltype(B().triCount);
    using R = typename B::Ray;
    using P = typename B::Vec3;
    for (unsigned mode : {0, 1, 2})
        for (unsigned n : {1, 2, 7, 50001}) {
            auto configure = [mode](auto &b) {
                b.settings.enableThreading = false;
                if (!mode)
                    return;
                b.c_trav = 2.75f;
                b.c_int = 0.625f;
                b.settings.keepSplitting = mode == 2;
                b.settings.useFullSweep = true;
                b.settings.useSpatialSplits = true;
                b.settings.useHPLOC = true;
                b.settings.postOptimize = true;
            };
            std::vector<V> boxes(2 * n);
            for (unsigned i = 0; i < n; i++) {
                auto &lo = boxes[2 * i];
                auto &hi = boxes[2 * i + 1];
                lo.x = F(i % 97);
                lo.y = F(i % 59);
                lo.z = F(i % 41);
                hi.x = lo.x + F(i % 3);
                hi.y = lo.y + F(i % 5);
                hi.z = lo.z + F(i % 7);
            }
            B tree;
            configure(tree);
            tree.BuildAABB(boxes.data(), n);
            auto dump = [](const B &tree) {
                emit(tree.SAHCost());
                emit(I(tree.Depth()));
                emit(I(tree.LeafCount()));
                emit(I(tree.NodeCount()));
                emit(I(tree.PrimCount()));
                emit(tree.usedNodes);
                for (unsigned i = 0; i < tree.usedNodes; i++)
                    if (i != 1) {
                        auto &node = tree.bvhNode[i];
                        for (int k = 0; k < 3; k++)
                            emit(node.aabbMin[k]);
                        emit(node.leftFirst);
                        for (int k = 0; k < 3; k++)
                            emit(node.aabbMax[k]);
                        emit(node.triCount);
                    }
                for (I i = 0; i < tree.idxCount; i++)
                    emit(tree.primIdx[i]);
            };
            dump(tree);
            if constexpr (sizeof(F) == 4) {
                BVH_GPU gpu;
                configure(gpu);
                gpu.BuildAABB(boxes.data(), n);
                emit(gpu.usedNodes);
                for (unsigned i = 0; i < gpu.usedNodes; i++)
                    emit(gpu.bvhNode[i]);
            }
            // Custom geometry is the top face of each box, including lines and points.
            B custom;
            configure(custom);
            custom.customUserdata = boxes.data();
            custom.customIntersect = [](R &ray, I id, void *ptr) {
                V *b = static_cast<V *>(ptr) + 2 * id;
                F t = (b[1].z - ray.O.z) / ray.D.z;
                F u = ray.O.x + t * ray.D.x - b[0].x, v = ray.O.y + t * ray.D.y - b[0].y;
                if (t <= 0 || t >= ray.hit.t || u < 0 || v < 0 || u > b[1].x - b[0].x ||
                    v > b[1].y - b[0].y)
                    return false;
                ray.hit.t = t;
                ray.hit.prim = id;
                ray.hit.u = u;
                ray.hit.v = v;
                return true;
            };
            custom.customIsOccluded = [](const R &ray, I id, void *ptr) {
                V *b = static_cast<V *>(ptr) + 2 * id;
                F t = (b[1].z - ray.O.z) / ray.D.z;
                F x = ray.O.x + t * ray.D.x, y = ray.O.y + t * ray.D.y;
                return t > 0 && t < ray.hit.t && x >= b[0].x && y >= b[0].y && x <= b[1].x &&
                       y <= b[1].y;
            };
            custom.Build(
                [](I id, P &lo, P &hi, void *ptr) {
                    V *b = static_cast<V *>(ptr) + 2 * id;
                    lo = P(b[0]);
                    hi = P(b[1]);
                },
                I(n));
            dump(custom);
            emit(I(custom.isOverAABBs()));
            emit(I(custom.isOverIndices()));
            emit(I(custom.isRefittable()));
            emit(I(custom.hasOrderedNodes()));
            // BuildAABB retains supplied callbacks independently of the box source.
            tree.customUserdata = custom.customUserdata;
            tree.customIntersect = custom.customIntersect;
            tree.customIsOccluded = custom.customIsOccluded;
            for (const B *query : {&custom, &tree}) {
                for (unsigned i = 0; i < 512; i++) {
                    P o(F(i % 101), F(i % 61), 64);
                    R r(o, P(0, 0, -1), i % 3 == 1 ? F(35) : F(80));
                    emit(uint8_t(query->IsOccluded(r)));
                    emit(query->Intersect(r));
                    emit(r.hit.t);
                    emit(r.hit.u);
                    emit(r.hit.v);
                    emit(r.hit.prim);
                    emit(r.hit.inst);
                }
            }
        }
}
int main() {
    compare<float, bvhvec4, BVH>();
    compare<double, bvhdbl3, BVH_Double>();
}
