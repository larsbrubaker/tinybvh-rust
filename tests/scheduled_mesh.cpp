// Each overload sees the same scrambled sequence of repeated triangles.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <vector>

template<class T> static void emit(T value) {
    if (std::fwrite(&value, sizeof value, 1, stdout) != 1) std::abort();
}

static void spawn(void (*fn)(void*), const void* p, uint32_t, void*) {
    emit(uint32_t(101));
    fn(const_cast<void*>(p)); // inline, while the caller's payload is still live
}
static void barrier(void*) { emit(uint32_t(102)); }
static void loop(uint32_t n, void (*fn)(uint32_t, void*), void* p, void*) {
    emit(n);
    while (n) {
        emit(--n);
        fn(n, p);
    }
}

template<class F, class I, class V> static void cases() {
    using Tree = tinybvh::impl::BVH<F,I>;
    struct Record { V point; V attributes; };
    constexpr I count = 50017, groups = 173;
    std::vector<V> verts(3 * groups);
    std::vector<I> faces(3 * count);
    std::vector<Record> records(3 * count + 2);
    for (I i = 0; i < groups; ++i) for (I k = 0; k < 3; ++k) {
        V& v = verts[3*i + k];
        v.x = F((i % 19) * 4 + (k == 1));
        v.y = F((i / 19) * 3 + (k == 2));
        v.z = F(i % 7) / 8;
    }
    for (I i = 0; i < count; ++i) for (I k = 0; k < 3; ++k) {
        faces[3*i + k] = 3 * ((i * 31) % groups) + k;
    }
    for (int mode = 0; mode < 3; ++mode) {
        const I n = mode == 1 ? 3*count + 2 : 3*groups;
        for (I j = 0; j < n; ++j) {
            records[j].attributes.x = F(-12345);
            records[j].point = j >= 3*count ? records[j].attributes :
                verts[mode == 1 ? faces[j] : j];
        }
        typename Tree::Slice slice(&records[0].point, n, sizeof(Record));
        for (bool sweep : {false, true}) {
            Tree b;
            b.context.spawn = spawn;
            b.context.barrier = barrier;
            b.context.parallel_for = loop;
            b.settings.useFullSweep = sweep;
            b.settings.useSIMDifavailable = false;
            b.settings.enableThreading = true;
            b.c_trav = 1.5f;
            b.c_int = 0.75f;
            if (mode == 0) b.Build(verts.data(), faces.data(), count);
            if (mode == 1) b.Build(slice);
            if (mode == 2) b.Build(slice, faces.data(), count);
            emit(uint32_t(103));
            emit(uint32_t(b.isIndexed()));
            emit(b.usedNodes);
            for (I i = 0; i < b.usedNodes; ++i) if (i != 1) {
                const auto& node = b.bvhNode[i];
                for (int k = 0; k < 3; ++k) emit(node.aabbMin[k]);
                for (int k = 0; k < 3; ++k) emit(node.aabbMax[k]);
                emit(node.leftFirst);
                emit(node.triCount);
            }
            for (I i = 0; i < count; ++i) emit(b.primIdx[i]);
        }
    }
}

int main() {
    cases<float, uint32_t, tinybvh::bvhvec4>();
    cases<double, uint64_t, tinybvh::bvhdbl3>();
}
