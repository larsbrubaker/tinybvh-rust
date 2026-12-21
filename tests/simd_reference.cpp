// Reuse the upstream scene factories and transform generators. Send the
// inputs as well as results since argument evaluation order varies by compiler.
#define main upstream_simd_main
#include "tests/tiny_bvh_simd_reference_test.cpp"
#undef main

template<typename T> void emit(T x) {
    if (fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}
template<class RayT, class Tree> void trace(const Tree& tree, int count) {
    uint32_t seed = 0x9E3779B9u;
    for (int i = 0; i < RAYS; ++i) {
        const float span = SCENE_SIZE * 1.4f, margin = SCENE_SIZE * 0.2f;
        bvhvec3 o(tinybvh_rndfloat(seed) * span - margin, tinybvh_rndfloat(seed) * span - margin,
                  tinybvh_rndfloat(seed) * span - margin);
        o.z += (i % count) * INST_SPACING;
        bvhvec3 d = tinybvh_rndvec3(seed);
        if ((i & 7) == 0) d[i % 3] = 0, d = tinybvh_normalize(d);
        for (float x : {o.x, o.y, o.z, d.x, d.y, d.z}) emit(x);
        RayT ray(o, d);
        emit(uint32_t(tree.Intersect(ray)));
        emit(ray.hit.t);
        if (ray.hit.t < BVH_FAR) {
            emit(ray.hit.u);
            emit(ray.hit.v);
            emit(uint64_t(ray.hit.prim));
            emit(uint64_t(ray.hit.inst));
            emit(uint8_t(tree.IsOccluded(RayT(o, d, ray.hit.t * 0.99f))));
        }
        emit(uint8_t(tree.IsOccluded(RayT(o, d))));
    }
}

template<class Acc> void compare(const Scene& scene, bool instances) {
    using Base = typename Acc::Base;
    using R = typename Base::Ray;
    Acc tree;
    tree.settings.enableThreading = false;
    Build(tree, scene);
    trace<R>(tree, 1);
    if (!instances) return;
    using Inst = typename Base::BLASInstance;
    Inst group[INSTANCES];
    for (int i = 0; i < INSTANCES; ++i) {
        group[i] = Inst(0);
        SetTransform(group[i], i);
        for (int j = 0; j < 16; ++j) emit(float(group[i].transform[j]));
    }
    Base* blas = &tree;
    typename Base::BVH tlas;
    tlas.Build(group, INSTANCES, &blas, 1);
    trace<R>(tlas, INSTANCES);
}
int main() {
    for (int i = 0; i < 3; ++i) {
        Scene s = i == 1 ? MakeGrid(48, 777) : MakeSoup(4000, 12345);
        if (i == 2) AddOpacityMaps(s, 4, 4321);
        emit(uint32_t(s.verts.size()));
        for (auto v : s.verts) for (float x : {v.x, v.y, v.z}) emit(x);
        emit(uint32_t(s.indices.size()));
        for (auto v : s.indices) emit(v);
        emit(uint32_t(s.opmap.size()));
        for (auto v : s.opmap) emit(v);
        compare<BVH4_CPU>(s, i == 0);
        compare<BVH8_CPU>(s, i == 0);
        compare<BVH4_Double>(s, i == 0);
    }
}
