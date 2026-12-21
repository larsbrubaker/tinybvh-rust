// Render the first Sponza view in the example's default leaf X-ray mode.
#include <bit>
#define FENSTER_H
#define TINYBVH_NO_SIMD
struct fenster { int keys[256] = {}; };
void fenster_update_title(fenster *, const char *) {}
#include "examples/tiny_bvh_dobb_test.cpp"
int main() {
    sceneIdx = 5;
    const auto &scene = scenes[sceneIdx];
    AddMesh(scene.meshPath[0], 1, bvhvec3(0), 0xffffff);
    if (triCount != 262267) return 1;
    GenerateViewPoints(scene.viewPointScale);
    dobbBvh.settings.enableThreading = false;
    InitBvhs();
    initViewPoint();
    threadCount = 1;
    phase = RENDERDOBB;
    fenster f;
    uint32_t image[SCRWIDTH * SCRHEIGHT] = {};
    RenderTick(dobbBvh, 0, f, image);
    return fwrite(image, 1, sizeof(image), stdout) != sizeof(image);
}
