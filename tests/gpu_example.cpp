// Compile the original host scene and the selected OpenCL kernels in one
// isolated Clang executable. Work items run serially, using IEEE reciprocal
// and normalization, with fusion only at explicit fma calls.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <fstream>
#include <vector>
#include <cmath>
#include <cstdio>
using namespace tinybvh;
#define SCRWIDTH 1280
#define SCRHEIGHT 720
struct fenster {
    int x = 0, y = 0, keys[256] = {};
};
static BVH_GPU bvh;
static bvhvec4 *tris = nullptr;
static int triCount = 0;
static uint32_t blueNoise[128 * 128 * 8];

template <class T> void emit(const T *data, size_t n = 1) {
    if (fwrite(data, sizeof(T), n, stdout) != n)
        abort();
}
#define HOST 1
#include GPU_EXAMPLE
#undef HOST

namespace cl {
using uint = uint32_t;
using float2 = float __attribute__((ext_vector_type(2)));
using float3 = float __attribute__((ext_vector_type(3)));
using float4 = float __attribute__((ext_vector_type(4)));
using int3 = int __attribute__((ext_vector_type(3)));
float2 make2(float x, float y) { return {x, y}; }
float3 make3(float x, float y, float z) { return {x, y, z}; }
float4 make4(float a) { return {a, a, a, a}; }
float4 make4(float3 v, float w) { return {v.x, v.y, v.z, w}; }
float4 make4(float x, float y, float z, float w) { return {x, y, z, w}; }
float as_float(uint v) {
    float f;
    memcpy(&f, &v, 4);
    return f;
}
uint as_uint(float v) {
    uint u;
    memcpy(&u, &v, 4);
    return u;
}
float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
float3 cross(float3 a, float3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float3 fast_normalize(float3 v) { return v * (1.f / std::sqrt(dot(v, v))); }
float native_recip(float v) { return 1.f / v; }
float3 native_recip(float3 v) { return 1.f / v; }
float3 fma(float3 a, float3 b, float3 c) {
    return {std::fma(a.x, b.x, c.x), std::fma(a.y, b.y, c.y), std::fma(a.z, b.z, c.z)};
}
using std::min, std::fmin, std::fmax, std::sqrt, std::fabs;
// OpenCL sin and cos are separate calls. Suppress Apple Clang's
// contraction to sincosf, whose reduction differs by one ulp.
__attribute__((noinline)) float sin(float x) { return std::sin(x); }
__attribute__((noinline)) float cos(float x) { return std::cos(x); }
float3 fmin(float3 a, float3 b) { return {fmin(a.x, b.x), fmin(a.y, b.y), fmin(a.z, b.z)}; }
float3 fmax(float3 a, float3 b) { return {fmax(a.x, b.x), fmax(a.y, b.y), fmax(a.z, b.z)}; }
float3 min(float3 a, float3 b) { return fmin(a, b); }
float3 sqrt(float3 a) { return {sqrt(a.x), sqrt(a.y), sqrt(a.z)}; }
int3 convert_int3(float3 a) { return {int(a.x), int(a.y), int(a.z)}; }
int atomic_dec(volatile int *p) { return (*p)--; }
int atomic_inc(volatile int *p) { return (*p)++; }
uint slot = 0, dims[2];
uint get_global_size(uint i) { return dims[i]; }
uint get_global_id(uint i) { return i ? slot / dims[0] : slot % dims[0]; }
#define global
#define kernel
#define STACK_SIZE 32
#define HOST 0
#include GPU_EXAMPLE
#undef HOST

void render(uint w, uint h, uint samples, bool move = false, bool pixelsOnly = false) {
    dims[0] = w;
    dims[1] = h;
    const uint n = w * h;
    auto v = [](bvhvec4 p) -> float4 { return {p.x, p.y, p.z, p.w}; };
    std::vector<PathState> a(n), b(n);
    std::vector<Potential> shadows(n * 3);
    std::vector<float4> sum(n);
    std::vector<uint> pixels(n);
    uint frame = 0, spp = 0;
    for (uint step = 0; step < samples; step++) {
        fenster window;
        if (move && (step == 2 || step == 3)) {
            window.keys['W'] = window.keys['R'] = window.keys[19] = window.keys[17] = 1;
        }
        // The frame counter in Tick is skipped on a moving frame.
        if (UpdateCamera(1.f / 32, window) || frame++ == 0) {
            std::fill(sum.begin(), sum.end(), float4{});
            spp = 0;
        }
        ++spp;
        if (!pixelsOnly) {
            emit(&spp);
            for (auto p : {rd.eye, rd.p0, rd.p1, rd.p2}) emit(&p);
        }
        slot = 0;
        SetRenderData(n, v(rd.eye), v(rd.p0), v(rd.p1), v(rd.p2), frame, w, h,
                      reinterpret_cast<float4 *>(bvh.bvhNode), bvh.bvh.primIdx,
                      reinterpret_cast<float4 *>(const_cast<bvhvec4 *>(&bvh.orderedVerts[0])),
                      ::blueNoise);
        for (slot = 0; slot < n; slot++)
            Generate(a.data(), spp * 19191);
        slot = 0;
        for (int i = 0; i < 3; i++) {
            Extend(a.data());
            if (i == 0 && !pixelsOnly)
                emit(a.data(), n);
            UpdateCounters1();
            Shade(sum.data(), a.data(), b.data(), shadows.data(), reinterpret_cast<float4 *>(tris),
                  spp - 1);
            UpdateCounters2();
            a.swap(b);
        }
        Connect(sum.data(), shadows.data());
        for (slot = 0; slot < n; slot++)
            Finalize(sum.data(), 1.f / float(spp), pixels.data());
        if (!pixelsOnly) emit(sum.data(), n);
        emit(pixels.data(), n);
    }
}
} // namespace cl
int main(int argc, char **argv) {
    if (argc != 3 && argc != 4)
        return 1;
    LoadBlueNoise();
    bvh.settings.enableThreading = false;
#define HOST 2
#include GPU_EXAMPLE
#undef HOST
    emit(&triCount);
    emit(tris, triCount * 3);
    emit(&bvh.usedNodes);
    emit(bvh.bvhNode, bvh.usedNodes);
    emit(bvh.bvh.primIdx, bvh.idxCount);
    emit(bvh.orderedVerts.data, bvh.idxCount * 48);
    emit(blueNoise, 128 * 128 * 8);
    fenster f;
    UpdateCamera(0, f);
    for (auto p : {rd.eye, rd.p0, rd.p1, rd.p2})
        emit(&p, 1);
    for (f.y = 0; f.y < SCRHEIGHT; f.y += 8)
        for (f.x = 0; f.x < SCRWIDTH; f.x += 8) {
#define HOST 3
#include GPU_EXAMPLE
#undef HOST
            emit(&r.hit.t);
            emit(&r.hit.u);
            emit(&r.hit.v);
            emit(&r.hit.prim);
            emit(&I);
        }
    cl::render(atoi(argv[1]), atoi(argv[2]), 1);
    if (argc == 4)
        cl::render(128, 72, atoi(argv[3]));
    if (std::getenv("TINYBVH_SPONZA_RGBA"))
        cl::render(SCRWIDTH, SCRHEIGHT, 4, false, true);
    cl::render(128, 72, 9, true);
    tinybvh::free64(tris);
}
