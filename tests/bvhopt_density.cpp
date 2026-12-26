// Compile the pinned DensityField methods unchanged. On macOS size_t is
// unsigned long and the header only supplies unsigned long long for u64.
#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <vector>
#include <fstream>
#include <type_traits>
namespace tinybvh {
template <class T, std::enable_if_t<std::is_same_v<T, size_t>, int> = 0> T tinybvh_min(T a, T b) {
    return tinybvh_min(uint64_t(a), uint64_t(b));
}
} // namespace tinybvh
using tinybvh::bvhvec3;
using tinybvh::bvhvec4;
#include FIELD
static std::ofstream out;
template <class T> void emit(T v) { out.write((char *)&v, sizeof(v)); }
static void run(std::vector<bvhvec4> &vertices, std::vector<uint32_t> indices, uint32_t n) {
    uint32_t count = uint32_t(indices.empty() ? vertices.size() : indices.size()) / 3;
    bvhvec3 lo(BVH_FAR), hi(-BVH_FAR);
    for (uint32_t i = 0; i < count * 3; i++) {
        bvhvec3 p = vertices[indices.empty() ? i : indices[i]];
        lo = tinybvh::tinybvh_min(lo, p);
        hi = tinybvh::tinybvh_max(hi, p);
    }
    DensityField field;
    field.Build(tinybvh::bvhvec4slice(vertices.data(), uint32_t(vertices.size()), sizeof(bvhvec4)),
                indices.empty() ? nullptr : indices.data(), count, lo, hi, n);
    for (auto v : {field.bmin, field.scale, field.cellSize})
        for (int k = 0; k < 3; k++)
            emit(v[k]);
    emit(field.cellDiag);
    for (double v : field.sat)
        emit(v);
    for (int i = -4; i <= 4 * int(n) + 4; i++)
        emit(field.Sample(i * 0.25, i * 0.125, n - i * 0.125));
    emit(field.AreaInside(lo, hi));
    for (uint32_t i = 0; i < count; i++) {
        bvhvec3 a(BVH_FAR), b(-BVH_FAR);
        for (int k = 0; k < 3; k++) {
            auto j = 3 * i + k;
            bvhvec3 p = vertices[indices.empty() ? j : indices[j]];
            a = tinybvh::tinybvh_min(a, p);
            b = tinybvh::tinybvh_max(b, p);
        }
        emit(field.AreaInside(a, b));
    }
}
int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    out.open(argv[2], std::ios::binary);
    std::vector<bvhvec4> real;
    if (!LoadMesh(argv[1], real))
        return 2;
    std::vector<bvhvec4> flat = {{-2, 0, 0, 0}, {1, 1, 0, 0}, {2, 0, 0, 0},
                                 {0, 0, 0, 0},  {0, 0, 0, 0}, {0, 0, 0, 0}};
    run(flat, {}, 1);
    run(flat, {}, 7);
    run(real, {12, 13, 14, 6, 7, 8, 3, 5, 4, 0, 1, 2}, 9);
    run(real, {}, 32);
    run(real, {}, 128);
    return out ? 0 : 3;
}
