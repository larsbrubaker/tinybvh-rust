// Native wide single-ray kernels add the complete primitive index to instIdx.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
using namespace tinybvh;

template<class Tree> void check() {
    Tree tree;
    bvhvec4 mesh[24]{};
    uint32_t maps[8]{};
    for (unsigned j = 0; j < 8; ++j) {
        for (unsigned k = 0; k < 3; ++k)
            mesh[3*j+k] = bvhvec4(float(k == 1), float(2*j + (k == 2)), 0, 0);
        maps[j] = j >= 4 ? 0xffff : 0;
    }
    tree.settings.enableThreading = tree.settings.useSIMDifavailable = false;
    tree.Build(mesh, 8);
    for (unsigned n : {0u, 4u}) {
        tree.SetOpacityMicroMaps(maps, n);
        for (uint32_t inst : {0u, 1u, 0x55555555u, 0xffffffffu})
            for (unsigned j = 0; j < 8; ++j) {
                Ray ray(bvhvec3(.25f, 2*j + .125f, 2), bvhvec3(0, -0.f, -1), 16);
                ray.hit.u = -0.f;
                ray.hit.v = -.25f;
                ray.SetHitPrim(37);
                ray.instIdx = inst << impl::bvh_inst_shift<uint32_t>;
                int32_t shadow = tree.IsOccluded(ray);
                int32_t cost = tree.Intersect(ray);
                if (fwrite(&shadow, 4, 1, stdout) != 1 || fwrite(&cost, 4, 1, stdout) != 1 ||
                    fwrite(&ray.hit, 16, 1, stdout) != 1) std::abort();
            }
    }
}

int main() {
    check<impl::BVH4_CPU<float, uint32_t>>();
#ifdef BVH_USEAVX2
    check<impl::BVH8_CPU<float, uint32_t>>();
#endif
}
