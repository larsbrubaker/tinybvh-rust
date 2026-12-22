// A fatal callback may run on any pool thread. Throwing from there does
// not reliably unwind to tbvh_build. Capture the first diagnostic in the
// dedicated child process and exit without re-entering pool shutdown.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include "tiny_bvh.h"

extern "C" void capture_pool_failure() {
    tinybvh::tinybvh_set_fatal_error_handler([](const char* message) {
        static std::atomic_flag reporting = ATOMIC_FLAG_INIT;
        if (!reporting.test_and_set()) {
            std::fputs(message, stderr);
            std::fflush(stderr);
            std::_Exit(42);
        }
        for (;;) std::this_thread::yield();
    });
}
