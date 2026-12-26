// Drive the unmodified example without a window. Capture both visualizations
// and separate primary, bounce and shadow counters, in rendering order.
#include <bit>
#include <sstream>
#define FENSTER_H
#define TINYBVH_NO_SIMD
struct fenster { int keys[256] = {}; };
void fenster_update_title(fenster *, const char *) {}
#include "examples/tiny_bvh_dobb_test.cpp"

template<class T> void emit(const T& value) {
    if (fwrite(&value, sizeof(value), 1, stdout) != 1) exit(2);
}
void vector3(bvhvec3 v) { emit(v.x); emit(v.y); emit(v.z); }
void counters(const TraversalStats &s) {
    emit(s.rayCount); emit(s.nodeVisits); emit(s.boxTests); emit(s.triTests);
}
static std::ostringstream report;
template<class T> void sweep(const T& bvh, const char* name) {
    const bool full = getenv("TINYBVH_FULL_DOBB") != nullptr;
    static uint32_t pixels[SCRWIDTH * SCRHEIGHT];
    for (auto mode : { LEAFXRAY, HEATMAP }) {
        renderOption = mode;
        TraversalStats primary, secondary, shadow;
        for (viewPointIdx = 0; viewPointIdx < NUMBEROFVIEWPOINTS; ++viewPointIdx) {
            initViewPoint();
            if (full) {
                threadCount = 4;
                fenster window;
                while (spp < targetSpp) {
                    resetStats();
                    RenderTick(bvh, 0, window, pixels);
                    counters(primHitStats); counters(secondHitStats); counters(shadowStats);
                    primary.add(primHitStats); secondary.add(secondHitStats); shadow.add(shadowStats);
                    emit(pixels);
                }
                continue;
            }
            // Full first frame, then one moving tile through all eight
            // accumulation steps, including the far pole of the sweep.
            const int first = viewPointIdx ? (viewPointIdx * 157) % 400 : 0;
            const int end = viewPointIdx ? first + 1 : 400;
            for (spp = 1; spp <= (viewPointIdx ? targetSpp : 1); ++spp) {
                TraversalStats p, s, h;
                tileIdx = end == 400 && first == 0 ? 1 : 400;
                TraceWorkerThread(bvh, pixels, 1.0f / spp, first, p, s, h);
                counters(p); counters(s); counters(h);
                primary.add(p); secondary.add(s); shadow.add(h);
                for (int tile = first; tile < end; ++tile)
                    for (int y = 0; y < 20; ++y) for (int x = 0; x < 20; ++x)
                        emit(pixels[(tile / 20 * 20 + y) * 400 + tile % 20 * 20 + x]);
            }
        }
        primHitStats = primary; secondHitStats = secondary; shadowStats = shadow;
        printStats(name);
    }
}
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    unsigned seed = 17, check = seed;
    bvhvec3 order(RandomFloat(seed), RandomFloat(seed), RandomFloat(seed));
    emit(uint32_t(order.x != RandomFloat(check)));
    sceneIdx = std::atoi(argv[1]);
    if (sceneIdx < 0 || sceneIdx >= sceneCount) return 1;
    for (const char* part : scenes[sceneIdx].meshPath) if (part) {
        const auto file = std::string(argv[2]) + "/" + std::string(part).substr(std::string(part).find_last_of('/') + 1);
        AddMesh(file.c_str(), 1, bvhvec3(0), 0xffffff);
    }
    emit(uint32_t(triCount));
    if (triCount == 0) return 1;
    GenerateViewPoints(scenes[sceneIdx].viewPointScale);
    for (const auto& c : viewPointCameras) {
        vector3(c.eye); vector3(c.view); vector3(c.p1); vector3(c.p2); vector3(c.p3);
    }
    dobbBvh.settings.enableThreading = false;
    InitBvhs();
    const auto& wide = dobbBvh.bvh8;
    emit(uint32_t(wide.usedNodes));
    for (uint32_t i = 0; i < wide.usedNodes; ++i) {
        const auto& node = wide.mbvhNode[i];
        vector3(node.aabbMin); vector3(node.aabbMax);
        emit(uint32_t(node.firstTri)); emit(uint32_t(node.triCount));
        emit(uint32_t(node.childCount));
        for (unsigned slot = 0; slot < 8; ++slot) emit(uint32_t(node.child[slot]));
    }
    for (int i = 0; i < triCount; ++i) emit(uint32_t(wide.bvh.primIdx[i]));
    auto* previous = std::cout.rdbuf(report.rdbuf());
    printMBVHSAH("MBVH8 Nodes");
    printDOBBSAHAndStats("DOBB Nodes");
    sweep(dobbBvh.bvh8, (std::string("MBVH8 BVH, scene: ") + scenes[sceneIdx].sceneName).c_str());
    sweep(dobbBvh, (std::string("DOBB BVH, scene: ") + scenes[sceneIdx].sceneName).c_str());
    std::cout.rdbuf(previous);
    const auto text = report.str();
    if (fwrite(text.data(), 1, text.size(), stdout) != text.size()) return 2;
}
