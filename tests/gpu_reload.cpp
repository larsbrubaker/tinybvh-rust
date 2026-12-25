// Native in-place Load must reject even a convertible BVH2 file.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
using namespace tinybvh;

template<class T> void check(const char* path) {
    auto receiver = T::Load("initial");
    auto source = T::Load("binary");
    if (receiver.triCount != 17 || source.triCount != 37 || !source.Save(path)) std::abort();
    uint32_t maps[37 * 2]{};
    receiver.SetOpacityMicroMaps(maps, 7);
    auto record = [&](bool ok) {
        uint32_t state[] = {ok, receiver.hasOpacityMicroMaps(), receiver.triCount, receiver.opmapN};
        if (fwrite(state, sizeof(state), 1, stdout)!=1) std::abort();
        if constexpr (std::is_same_v<T,BVH8_CWBVH>) {
            if (fwrite(receiver.bvh8Data,16,receiver.usedBlocks,stdout)!=receiver.usedBlocks) std::abort();
            if (fwrite(receiver.bvh8Tris,16,receiver.usedTriBlocks,stdout)!=receiver.usedTriBlocks) std::abort();
        } else {
            auto data = [&] {
                if constexpr (std::is_same_v<T,CWBVH8_AMD_HW>) return receiver.bvh8Data;
                else return receiver.bvh4Data;
            }();
            if (fwrite(data,16,receiver.usedBlocks,stdout)!=receiver.usedBlocks) std::abort();
        }
    };
    record(receiver.Load(path, 17));
    record(receiver.Load("binary", 37));
    record(receiver.Load(path, 37));
    record(receiver.Load("initial", 17));
    receiver.SetOpacityMicroMaps(nullptr, 0);
    record(receiver.Load(path, 37));
    receiver.SetOpacityMicroMaps(maps, 4);
    record(receiver.Load(path, 17));
    record(receiver.Load(path, 37));
}

int main() {
    check<BVH4_GPU>("gpu4");
    check<BVH4_AMD_HW>("box32");
    check<CWBVH8_AMD_HW>("gfx12");
    check<BVH8_CWBVH>("cw");
}
