// Compile the pinned C implementation once. Also exercise the static C++
// MBVH load overloads, which have no C layout ID.
#include "tiny_bvh_c.cpp"
#include "support/cache_convert.h"

extern "C" void wide_loads(const char *single, const char *dbl) {
    std::vector<uint32_t> log;
    BVHContext ctx;
    ctx.userdata = &log;
    ctx.parallel_for = [](uint32_t n, void (*body)(uint32_t,void*), void *data, void *user) {
        auto& trace = *static_cast<std::vector<uint32_t>*>(user);
        trace.push_back(n);
        while (n) {
            trace.push_back(--n);
            body(n, data);
        }
    };
    auto flush = [&]() {
        for (auto word : log) write_value(word);
        write_value(UINT32_MAX);
        log.clear();
    };
    convert_wide<4,float,uint32_t>(single, ctx); flush();
    convert_wide<8,float,uint32_t>(single, ctx); flush();
    convert_wide<4,double,uint64_t>(dbl, ctx); flush();
    convert_wide<8,double,uint64_t>(dbl, ctx); flush();
}
