// Pull the candidate table, build lambda, reference recovery and complete
// subtree pre-pass from the pinned tool. No optimizer round is run here.
#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <algorithm>
#include <vector>
#include <fstream>
using tinybvh::bvhvec3;
using tinybvh::bvhvec4;
#include CANDIDATES
static std::ofstream out;
template <class T> void emit(T x) { out.write((char *)&x, sizeof(x)); }
static void vec(bvhvec3 v) {
    for (int k = 0; k < 3; k++)
        emit(v[k]);
}
static void run(const std::vector<bvhvec4> &tris, unsigned count, unsigned target, bool explode,
                bool noSplits, bool filtered, bool rebuild) {
    GeometryFilter filter;
    if (filtered)
        AuditGeometry(tris, true, filter);
    for (unsigned candidate = 0; candidate < count; candidate++) {
        tinybvh::BVH bvh;
        const auto &info = g_target[target];
        struct {
            bool explodeLeaves;
            unsigned maxLeafPrims;
        } set = {explode, 0};
        bool serial = count > 2;
        PrePass pre;
        pre.quiet = true;
        float cTrav = C_TRAV, cInt = C_INT;
#include BUILD_LAMBDA
        build();
        std::string name = CandidateName(candidate);
        emit(uint32_t(name.size()));
        out.write(name.data(), name.size());
        emit(bvh.SAHCost());
        emit(bvh.EPOCost());
        double gain = rebuild ? RebuildSubtrees(bvh, pre) : 0.;
        emit(gain);
        emit(bvh.SAHCost());
        emit(bvh.EPOCost());
        emit(bvh.usedNodes);
        emit(bvh.idxCount);
        std::vector<Optimizer::Ref> refs(bvh.idxCount);
        for (unsigned i = 0; i < bvh.usedNodes; i++) {
            if (i == 1 && gain == 0)
                continue;
            auto &n = bvh.bvhNode[i];
            vec(n.aabbMin);
            vec(n.aabbMax);
            emit(n.leftFirst);
            emit(n.triCount);
            for (unsigned j = 0; j < n.triCount; j++) {
                unsigned k = n.leftFirst + j;
                refs[k] = RecoverRef(bvh.verts, bvh.vertIdx, bvh.primIdx[k], n.aabbMin, n.aabbMax);
            }
        }
        for (auto &r : refs) {
            vec(r.bmin);
            vec(r.bmax);
            emit(r.primIdx);
            emit(r.clipped);
        }
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 1;
    out.open(argv[3], std::ios::binary);
    std::vector<bvhvec4> small, real;
    if (!LoadMesh(argv[1], small) || !LoadMesh(argv[2], real))
        return 2;
    emit(CAND_MAX);
    run(small, CAND_MAX, TGT_BVH, true, false, false, false);
    run(small, CAND_SWEEP, TGT_BVH4CPU, false, false, true, false);
    run(small, CAND_DEFAULT, TGT_BVH8CWBVH, true, true, false, true);
    run(small, CAND_DEFAULT, TGT_BVH, false, false, false, true);
    run(real, CAND_DEFAULT, TGT_BVH, true, false, false, false);
    run(real, CAND_DEFAULT, TGT_BVH, true, false, false, true);
    run(small, CAND_SWEEP, TGT_BVH, true, false, false, true);
    return out ? 0 : 3;
}
