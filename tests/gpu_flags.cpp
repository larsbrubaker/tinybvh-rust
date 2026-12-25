// BVH_GPU has its own BVHBase. Check it independently of the retained BVH2.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

void dump(const BVH_GPU &gpu) {
    uint32_t flags[] = {gpu.CacheHeader(),   gpu.isRefittable(),       gpu.isRebuildable(),
                        gpu.mayHaveHoles(),  gpu.hasOrderedNodes(),    gpu.isOverAABBs(),
                        gpu.isOverIndices(), gpu.hasOpacityMicroMaps()};
    if (fwrite(flags, sizeof(flags), 1, stdout) != 1)
        std::abort();
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    auto file = fopen("cpp-reference/testdata/bunny.bin", "rb");
    uint32_t count;
    if (!file || fread(&count, 4, 1, file) != 1)
        return 2;
    std::vector<bvhvec4> v(3 * count);
    if (fread(v.data(), 48, count, file) != count)
        return 3;
    fclose(file);
    for (uint32_t n : {1, 2, 127, 257}) {
        std::vector<uint32_t> faces(n * 3), maps(n, 1);
        for (uint32_t i = 0; i < 3 * n; i++)
            faces[i] = i;
        BVH source;
        source.settings.enableThreading = source.settings.useSIMDifavailable = false;
        source.Build(v.data(), faces.data(), n);
        source.SetOpacityMicroMaps(maps.data(), 1);
        BVH_GPU external;
        external.ConvertFrom(source);
        dump(external);
        if (!source.Save(argv[1], true))
            return 4;
        dump(BVH_GPU::Load(argv[1]));
        external.SetOpacityMicroMaps(nullptr, 0);
        dump(external);
        external.Optimize(1, 8);
        dump(external);

        BVH_GPU gpu;
        gpu.settings.enableThreading = gpu.settings.useSIMDifavailable = false;
        gpu.Build(v.data(), n);
        dump(gpu);
        gpu.SetOpacityMicroMaps(maps.data(), 1);
        dump(gpu);
        gpu.Optimize(1, 8);
        dump(gpu);
        gpu.SetOpacityMicroMaps(nullptr, 0);
        dump(gpu);
        gpu.BuildHQ(v.data(), faces.data(), n);
        dump(gpu);
        if (!gpu.bvh.Save(argv[1], true))
            return 5;
        dump(BVH_GPU::Load(argv[1]));
        gpu.Optimize(1, 8);
        dump(gpu);
        std::vector<bvhvec4> boxes(2 * n);
        for (unsigned i = 0; i < n; i++) {
            boxes[2 * i] = v[3 * i];
            boxes[2 * i + 1] = boxes[2 * i] + bvhvec4(1, 1, 1, 0);
        }
        // Rust BuildAABB creates a fresh layout. Reusing the indexed
        // GPU object above would preserve its old overIndices flag.
        BVH_GPU fresh;
        fresh.settings.enableThreading = false;
        fresh.BuildAABB(boxes.data(), n);
        dump(fresh);
        fresh.SetOpacityMicroMaps(maps.data(), 1);
        dump(fresh);
        fresh.Optimize(1, 8);
        dump(fresh);
    }
#ifndef TINYBVH_NO_SIMD
    BVH_GPU native;
    native.settings.enableThreading = false;
    native.Build(v.data(), count);
    dump(native);
    native.Optimize(1, 8);
    dump(native);
#endif
}
