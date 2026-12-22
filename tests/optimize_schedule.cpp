// PoolAvailable controls the numerical partition even if all work runs inline.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>

template<class F, class I> struct Probe : tinybvh::impl::BVHBase<F,I> {
    void run() {
        this->context.parallel_for = [](uint32_t n, void (*fn)(uint32_t, void*), void* p, void*) {
            for (uint32_t i = 0; i < n; ++i) fn(i, p);
        };
        for (bool enabled : {false,true}) {
            this->settings.enableThreading = enabled;
            for (uint32_t n : {1u,8191u,8192u,16383u,16384u,24577u,2097151u,2097152u,UINT32_MAX}) {
                uint32_t tasks = this->TaskCount(this->PoolAvailable(), n, OPTIMIZE_NODES_PER_TASK, OPTIMIZE_TASKS);
                std::printf("%u ", tasks);
                for (uint32_t s = 0; s <= tasks; ++s)
                    std::printf("%u ", (uint32_t)this->SliceStart(n, s, tasks));
            }
        }
    }
};
int main() {
    Probe<float,uint32_t>().run();
    Probe<double,uint64_t>().run();
}
