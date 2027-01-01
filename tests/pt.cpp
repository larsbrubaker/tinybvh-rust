// Drive the original path tracer in a private working directory. Keep the
// per-pixel floats as well as the display bytes to catch hidden rounding errors.
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>
#define FENSTER_H
#define NO_THREADED_BUILDS
#define TINYBVH_NO_SIMD
struct fenster { int keys[256] = {}; };
void fenster_update_title(fenster*, const char*) {}
#include "examples/tiny_bvh_pt.cpp"

int main() {
    Init();
    threadCount = threadCount ? threadCount : 1;
    // The light uses two random arguments, the bounce uses three. Verify
    // both expressions before selecting one of the two supported orders.
    unsigned a = 47, b = 47, c = 47;
    const bvhvec3 light(RandomFloat(a), 0, RandomFloat(a));
    const bvhvec3 bounce(RandomFloat(b), RandomFloat(b), RandomFloat(b));
    const float first = RandomFloat(c);
    const float second = RandomFloat(c);
    const float third = RandomFloat(c);
    const bool reverse = light.x == second;
    if (light.x != (reverse ? second : first) || light.z != (reverse ? first : second) ||
        bounce.x != (reverse ? third : first) || bounce.y != second ||
        bounce.z != (reverse ? first : third)) return 2;
    std::ofstream out("frames.bin", std::ios::binary);
    out.put(reverse);
    // FP_FAST_FMAF can differ from Rust target_feature even on the same CPU.
    // The separate product rounds to 1, while the fused result is -2^-46.
    volatile float x = 1.0f + 0x1p-23f, y = 1.0f - 0x1p-23f;
    out.put(tinybvh_fma(x, y, -1.f) != 0.f);
    constexpr int count = SCRWIDTH * SCRHEIGHT;
    std::vector<uint32_t> pixels(count);
    static_assert(sizeof(bvhvec3) == 12);
    for (const char* keys : {"", "", "AWR\024\021", "", "DSF\023\022", "ADWSRF\024\023\021\022", "", ""}) {
        fenster f;
        while (*keys) f.keys[int(*keys++)] = 1;
        Tick(1.f / 32, f, pixels.data());
        const int state[] = { frameIdx, spp - 1 };
        out.write((const char*)state, sizeof(state));
        for (auto v : {eye, view, p1, p2, p3}) out.write((const char*)&v, sizeof(v));
        out.write((const char*)accumulator, sizeof(accumulator));
        out.write((const char*)pixels.data(), count * 4);
    }
    Shutdown();
    // Probe every simultaneous combination, including zero duration, without
    // writing another camera file or tracing another 1,024 full frames.
    const int inputs[] = {'A','D','W','S','R','F',20,19,17,18};
    for (int mask = 0; mask < 1024; mask++) {
        fenster f;
        for (int i = 0; i < 10; i++) f.keys[inputs[i]] = (mask >> i) & 1;
        out.put(UpdateCamera(float(mask % 17) / 503.f, f));
        for (auto v : {eye, view, p1, p2, p3}) out.write((const char*)&v, sizeof(v));
    }
    free64(tris);
    return out.flush() ? 0 : 1;
}
