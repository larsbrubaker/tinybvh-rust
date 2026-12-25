// Compare direct BuildSIMD and the ordinary Build dispatcher. The latter
// records leafsSplit and may route a binned spatial request to SBVH.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

int main(int argc, char** argv) {
    if (argc != 8) return 1;
    const uint32_t n = std::atoi(argv[1]);
    const int mode = std::atoi(argv[2]), layout = std::atoi(argv[3]);
    const bool force = std::atoi(argv[4]), threaded = std::atoi(argv[5]);
    const bool direct = std::atoi(argv[6]), reload = std::atoi(argv[7]);
    const bool indexed = layout & 1, strided = layout & 2;
    const uint32_t step = strided ? 2 : 1;
    std::vector<bvhvec4> vertices(step * n * 3, bvhvec4(123));
    std::vector<uint32_t> faces(n * 3);
    FILE* f = std::fopen("mesh", "rb");
    if (!f) return 2;
    for (uint32_t i=0; i<n*3; ++i) {
        auto& v = vertices[step*i];
        if (std::fread(&v, 12, 1, f) != 1) return 3;
        v.w = 0;
        faces[i] = (i / 3) * 3 + (i + 1) % 3;
    }
    std::fclose(f);
    BVHContext ctx;
    ctx.malloc = [](size_t bytes, void*) { return memset(malloc64(bytes), 0, bytes); };
    BVH tree(ctx);
    BVH::Slice slice(vertices.data(), 3*n, step*sizeof(bvhvec4));
    const bool external = indexed && (mode == 3 || mode == 6 || (mode == 4 && direct));
    if (reload) {
        if (external) {
            // The declared count includes presplit fragments. Supply real
            // backing for every record before saving the loaded image.
            std::ifstream in("rust", std::ios::binary);
            uint32_t count = 0;
            in.seekg(4);
            if (!in.read((char*)&count,4) || count <= n || count > 2*n) return 7;
            faces.resize(3*count);
            for (uint32_t i=n; i<count; ++i)
                for (int k=0; k<3; ++k) faces[3*i+k]=faces[3*(2*n-1-i)+k];
            if (!tree.Load("rust", slice, faces.data(), count)) return 8;
        } else if (!tree.Load("rust", BVH::Slice(nullptr, 0, 0))) return 4;
        if (!tree.Save("loaded")) return 5;
        // Build on fresh, shorter geometry using only restored settings.
        std::vector<bvhvec4> next(51);
        for (int i=0; i<51; i++) next[i] = vertices[step*i];
        tree.Build(next.data(), 17);
        return tree.Save("rebuilt") ? 0 : 6;
    }
    auto& s = tree.settings;
    s.useSIMDifavailable = true;
    s.enableThreading = threaded;
    s.keepSplitting = force;
    s.binnedBVH = mode == 0 || mode == 3 || mode == 4;
    s.useSpatialSplits = mode == 2 || mode == 4 || mode == 5;
    s.usePresplitting = mode >= 3;
    if (s.usePresplitting) s.presplitFactor = .375f;
    s.presplitPostPass = !threaded;
    if (!s.binnedBVH) {
        s.bonsaiGridPrims = 64;
        s.bonsaiPruneFactor = .125f;
        s.bonsaiTopTree = (mode + 2 * threaded) % 4;
    }
    if (direct) tree.BuildSIMD(slice, indexed ? faces.data() : nullptr, indexed ? n : 0);
    else tree.Build(slice, indexed ? faces.data() : nullptr, indexed ? n : 0);
    // Concurrent siblings can reserve node numbers in different orders.
    // Compact is also part of the cache path for parallel cases.
    if (n >= 50000) tree.Compact();
    return tree.Save("cpp", !external) ? 0 : 9;
}
