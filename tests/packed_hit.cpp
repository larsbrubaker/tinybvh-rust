// Build separately for each upstream INST_IDX_BITS configuration.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;
template <class T> void emit(T x) {
    if (std::fwrite(&x, sizeof(x), 1, stdout) != 1)
        std::abort();
}
template <class F, class I> void record(const impl::Ray<F, I> &r) {
    if constexpr (impl::bvh_packed_inst<I>) {
        // The first sixteen bytes of a packed intersection are contiguous,
        // including t, u, v, prim. Never emit the pointer or user storage.
        if (std::fwrite(&r.hit, 16, 1, stdout) != 1)
            std::abort();
    } else {
        emit(r.hit.t);
        emit(r.hit.u);
        emit(r.hit.v);
        emit(r.hit.prim);
        emit(r.hit.inst);
    }
}
template <class F, class I, class V, class Vertex> void check() {
    using R = impl::Ray<F, I>;
    using Tree = impl::BVH<F, I>;
    const I limit = I(1) << INST_IDX_BITS;
    // Exercise excess IDs at small widths without allocating 2^31 instances.
    const I count = limit < 8 ? 8 : limit > 4096 ? 4096 : limit;
    for (I inst : {I(0), I(1), limit - 1, limit, I(-1)})
        for (I prim : {I(0), I(7), I(0xabcdef12), I(-1)}) {
            R r(V(0), V(0, 0, 1), F(-0.0));
            r.hit.u = F(0.125);
            r.hit.v = F(-0.5);
            r.instIdx = inst << impl::bvh_inst_shift<I>;
            r.SetHitPrim(prim);
            record(r);
        }
    std::vector<Vertex> mesh(24);
    for (I j = 0; j < 8; j++)
        for (I k = 0; k < 3; k++) {
            Vertex &v = mesh[j * 3 + k];
            v.x = F(k == 1);
            v.y = F(j * 2 + (k == 2));
            v.z = 0;
        }
    Tree blas, tlas;
    impl::BVH4_CPU<F, I> four;
    impl::BVH8_CPU<F, I> eight;
    impl::BVHBase<F, I> *list[] = {&blas, &four, &eight};
    for (auto b : list)
        b->settings.enableThreading = b->settings.useSIMDifavailable = false;
    blas.Build(mesh.data(), 8);
    four.Build(mesh.data(), 8);
    eight.Build(mesh.data(), 8);
    std::vector<impl::BLASInstance<F, I>> instances(count);
    for (I j = 0; j < count; j++) {
        instances[j].transform[3] = F(j * 2);
        instances[j].blasIdx = j % 3;
        instances[j].mask = 1 << (j % 3);
    }
    tlas.settings.enableThreading = tlas.settings.useSIMDifavailable = false;
    tlas.Build(instances.data(), count, list, 3);
    // IDs 0..3 and 4..7 alias when only one or two primitive bits
    // remain. Opacity must use the original triangle index.
    uint32_t maps[8] = {0, 0, 0, 0, 0xffff, 0xffff, 0xffff, 0xffff};
    for (bool mapped : {false, true}) {
        if (mapped)
            for (auto b : list)
                b->SetOpacityMicroMaps(maps, 4);
        R rays[64];
        for (I i = 0; i < 64; i++) {
            const I j = (count - 1 - i) % count;
            R ray(V(F(2 * j) + F(0.25), F(2 * (i % 8)) + F(0.125), 2), V(0, -0., -1),
                  i % 11 == 1 ? F(1) : F(16));
            ray.mask = i % 7 == 3 ? 0 : 7;
            if (mapped) {
                ray.hit.u = F(-0.);
                ray.hit.v = F(-.25);
                ray.SetHitPrim(37);
            }
            rays[i] = ray;
            emit(int32_t(tlas.IsOccluded(ray)));
            emit(int32_t(tlas.Intersect(ray)));
            record(ray);
        }
        bool shadow[64];
        emit(int32_t(tlas.IsOccludedBundle(rays, shadow)));
        for (bool x : shadow)
            emit(int32_t(x));
        emit(int32_t(tlas.IntersectBundle(rays)));
        for (auto &r : rays)
            record(r);
    }

    // Two overlapping callback primitives, repeated at equal distance in
    // four TLAS instances. High primitive IDs exercise every mask bit.
    Tree custom, tied;
    custom.settings.enableThreading = tied.settings.enableThreading = false;
    custom.customIntersect = [](R &ray, I id, void *) {
        if (ray.hit.t < 2 || (ray.hit.t == 2 && ray.O.x != F(.5)) || (id == 0 && ray.O.x > F(.5)))
            return false;
        ray.hit.t = 2;
        ray.hit.u = ray.O.x;
        ray.hit.v = F(-0.);
        ray.hit.prim = id == 0 ? I(-1) : I(0xabcdef12);
        if constexpr (!impl::bvh_packed_inst<I>) ray.hit.inst = 999;
        return true;
    };
    custom.customIsOccluded = [](const R &ray, I id, void *) {
        return ray.hit.t > 2 && (id != 0 || ray.O.x <= F(.5));
    };
    custom.Build(
        [](I, V &lo, V &hi, void *) {
            lo = V(0);
            hi = V(1, 1, 0);
        },
        I(2));
    for (I inst : {I(0), limit - 1, limit, I(-1)}) {
        for (F x : {F(.25), F(.75)}) {
            R ray(V(x, F(.25), 2), V(0, 0, -1));
            ray.instIdx = inst << impl::bvh_inst_shift<I>;
            if constexpr (!impl::bvh_packed_inst<I>) ray.hit.inst = 222;
            emit(int32_t(custom.Intersect(ray)));
            if (ray.instIdx != (inst << impl::bvh_inst_shift<I>)) std::abort();
            record(ray);
        }
    }
    impl::BVHBase<F, I> *customList[] = {&custom};
    impl::BLASInstance<F, I> copies[4];
    for (unsigned i = 0; i < 4; i++) {
        copies[i].blasIdx = 0;
        copies[i].mask = 1u << i;
    }
    tied.Build(copies, 4, customList, 1);
    for (unsigned i = 0; i < 64; i++) {
        R ray(V(i & 1 ? F(.75) : F(.25), F(.25), 2), V(0, 0, -1), i % 11 ? F(4) : F(2));
        ray.mask = i >> 1;
        emit(int32_t(tied.IsOccluded(ray)));
        emit(int32_t(tied.Intersect(ray)));
        record(ray);
    }

    // The callback accepts an exact tie at x = .5. TLAS traversal copies
    // back its complete record, including IDs and the sign of zero.
    for (unsigned mask = 0; mask < 16; ++mask) {
        R ray(V(F(.5), F(.25), 2), V(0, 0, -1), F(2));
        ray.mask = mask;
        ray.hit.u = F(-.25); ray.hit.v = F(0);
        ray.SetHitPrim(37);
        emit(int32_t(tied.Intersect(ray)));
        record(ray);
    }

    // Aim at reproducible interior samples in the first 1,024 bunny triangles.
    FILE *file = fopen("cpp-reference/testdata/bunny.bin", "rb");
    uint32_t n;
    if (!file || fread(&n, 4, 1, file) != 1 || n < 1024)
        abort();
    std::vector<Vertex> bunny(3072);
    for (auto &v : bunny) {
        float xyz[4];
        if (fread(xyz, 4, 4, file) != 4)
            abort();
        v.x = F(xyz[0]);
        v.y = F(xyz[1]);
        v.z = F(xyz[2]);
    }
    fclose(file);
    Tree real;
    real.settings.enableThreading = real.settings.useSIMDifavailable = false;
    real.Build(bunny.data(), 1024);
    uint32_t seed = 47;
    for (unsigned i = 0; i < 128; i++) {
        seed = 1664525 * seed + 1013904223;
        const uint32_t j = (seed >> 22) * 3;
        const V p = (V(bunny[j]) + V(bunny[j + 1]) + V(bunny[j + 2]) * F(2)) * F(.25);
        for (I inst : {I(0), I(seed)}) {
            R ray(p + V(0, 0, 2), V(0, 0, -1));
            ray.instIdx = inst << impl::bvh_inst_shift<I>;
            emit(int32_t(real.IsOccluded(ray)));
            emit(int32_t(real.Intersect(ray)));
            record(ray);
        }
    }
}
int main() {
    check<float, uint32_t, bvhvec3, bvhvec4>();
    check<double, uint64_t, bvhdbl3, bvhdbl3>();
}
