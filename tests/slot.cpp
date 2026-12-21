// Exercise the pinned BVH8_CWBVH entry point independently of ConvertFrom.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <type_traits>

int main() {
    using namespace tinybvh;
    BVH8_CWBVH tree;
    auto &wide = tree.bvh8;
    using Node = decltype(wide.mbvhNode[0]);
    alignas(64) std::remove_reference_t<Node> nodes[9] = {};
    wide.mbvhNode = nodes;
    bvhvec3 lo, scale;
    while (fread(&lo, 12, 1, stdin) == 1) {
        if (fread(&scale, 12, 1, stdin) != 1)
            std::abort();
        for (auto &node : nodes) {
            if (fread(&node.aabbMin, 12, 1, stdin) != 1 || fread(&node.aabbMax, 12, 1, stdin) != 1)
                std::abort();
        }
        if (fread(nodes[0].child, 4, 8, stdin) != 8)
            std::abort();
        alignas(16) uint8_t q[48];
        auto permutation = tree.SlotPermutation(wide, 0, lo, scale.x, scale.y, scale.z, q);
        if (fwrite(&permutation, 4, 1, stdout) != 1 || fwrite(q, 1, sizeof(q), stdout) != sizeof(q))
            std::abort();
    }
    wide.mbvhNode = nullptr; // the fixture owns the nodes
    return ferror(stdin) != 0;
}
