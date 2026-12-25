// Headless driver for the unmodified example, plus per-ray field comparisons.
#include <cstdio>
#include <cmath>
#define FENSTER_H
#define TINYBVH_NO_SIMD
struct fenster {
    int keys[256] = {};
};
void fenster_update_title(fenster *, const char *) {}
#include "examples/tiny_bvh_voxel.cpp"
int main() {
    Init();
    fenster f;
    auto image = new uint32_t[SCRWIDTH * SCRHEIGHT]();
    Tick(0, f, image);
    if (fwrite(image, 4, SCRWIDTH * SCRHEIGHT, stdout) != SCRWIDTH * SCRHEIGHT)
        return 1;
    delete[] image;
    Shutdown();
    // A deterministic sparse field with both positive and negative boundary entries.
    for (unsigned z = 0; z < 256; z += 7)
        for (unsigned y = 0; y < 256; y += 11)
            for (unsigned x = 0; x < 256; x += 13)
                voxels.Set(x, y, z, 0x1000000 | (z << 16) | (y << 8) | x);
    voxels.UpdateTopGrid();
    uint32_t map = 0;
    for (unsigned n : {0u, 1u, 4u, 0u, 1u}) {
        voxels.SetOpacityMicroMaps(n ? &map : nullptr, n);
        uint32_t flags[] = {voxels.CacheHeader(), voxels.isRefittable(), voxels.isRebuildable(),
            voxels.mayHaveHoles(), voxels.hasOrderedNodes(), voxels.isOverAABBs(),
            voxels.isOverIndices(), voxels.hasOpacityMicroMaps()};
        if (fwrite(flags, sizeof(flags), 1, stdout) != 1) return 2;
    }
    BLASInstance instances[2];
    instances[0].transform[3] = 2.0f;
    instances[1].transform[0] = 0.75f;
    instances[1].transform[7] = 0.125f;
    BVHBase *objects[] = {&voxels};
    BVH tlas;
    tlas.settings.useSIMDifavailable = false;
    tlas.Build(instances, 2, objects, 1);
    float r[7];
    while (fread(r, 4, 7, stdin) == 7) {
        Ray ray(bvhvec3(r[0], r[1], r[2]), bvhvec3(r[3], r[4], r[5]), r[6]);
        ray.instIdx = 0xfabc1234;
        ray.hit.inst = 222;
        uint32_t shadow = voxels.IsOccluded(ray), steps = voxels.Intersect(ray);
        bvhvec3 normal = voxels.GetNormal(ray);
        fwrite(&steps, 4, 1, stdout);
        fwrite(&shadow, 4, 1, stdout);
        fwrite(&ray.hit.t, 4, 1, stdout);
        fwrite(&ray.hit.prim, 4, 1, stdout);
        fwrite(&normal, 4, 3, stdout);
        Ray world(bvhvec3(r[0], r[1], r[2]), bvhvec3(r[3], r[4], r[5]), r[6]);
        world.instIdx = 17;
        world.hit.inst = 333;
        shadow = tlas.IsOccluded(world);
        steps = tlas.Intersect(world);
        fwrite(&steps, 4, 1, stdout);
        fwrite(&shadow, 4, 1, stdout);
        fwrite(&world.hit.t, 4, 1, stdout);
        fwrite(&world.hit.prim, 4, 1, stdout);
        fwrite(&world.hit.inst, 4, 1, stdout);
        fwrite(&world.instIdx, 4, 1, stdout);
        fwrite(&ray.hit.inst, 4, 1, stdout);
        fwrite(&ray.instIdx, 4, 1, stdout);
    }
}
