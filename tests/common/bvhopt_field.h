// On macOS size_t is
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
