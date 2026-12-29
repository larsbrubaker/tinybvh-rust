#include "common/bvhopt_field.h"
#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
static std::ofstream out;
template <class T> void emit(T x) { out.write((char *)&x, sizeof(x)); }
#include FIELD

// SplitLeafs appends whole child pairs to the work tree without growing
// its pool. ConvertFrom otherwise allocates just the current verbose slots,
// which can be fewer than twice the number of spatial references.
static tinybvh::BVH &gateWork(RoundGate &gate, uint32_t target) {
    using namespace tinybvh;
    switch (target) {
    case TGT_BVH4CPU:
        return dynamic_cast<WideGate<BVH4_CPU, 4> &>(gate).work;
    case TGT_BVH8CPU:
        return dynamic_cast<WideGate<BVH8_CPU, 8> &>(gate).work;
    case TGT_BVH4GPU:
        return dynamic_cast<WideGate<BVH4_GPU, 4> &>(gate).work;
    case TGT_BVH8CWBVH:
        return dynamic_cast<WideGate<BVH8_CWBVH, 8> &>(gate).work;
    case TGT_BVH4AMDHW:
        return dynamic_cast<WideGate<BVH4_AMD_HW, 4> &>(gate).work;
    case TGT_CWBVH8AMDHW:
        return dynamic_cast<WideGate<CWBVH8_AMD_HW, 8> &>(gate).work;
    default:
        return dynamic_cast<BinaryGate &>(gate).work;
    }
}
static void run(const std::vector<bvhvec4> &tris, bool real) {
    tinybvh::BVH seed;
    seed.settings.bonsaiTopTree = tinybvh::BONSAI_TOP_CHEAPEST;
    seed.Build(tris.data(), tris.size() / 3);
    RaySet fit;
    GenerateRays(seed, 257, 0x12345678u ^ 0x9E3779B9u, fit);
    emit(uint32_t(fit.Count()));
    for (size_t i = 0; i < fit.Count(); ++i) {
        for (int k = 0; k < 3; ++k)
            emit(fit.O[i][k]);
        for (int k = 0; k < 3; ++k)
            emit(fit.D[i][k]);
    }
    for (unsigned target : {TGT_BVH, TGT_BVH4CPU, TGT_BVH8CWBVH, TGT_BVH4AMDHW, TGT_CWBVH8AMDHW}) {
        if (real && target != TGT_BVH && target != TGT_BVH4CPU)
            continue;
        for (unsigned guided = 0; guided < 2; guided++)
            for (unsigned metric : {METRIC_SAH, METRIC_EPO, METRIC_RAYCOST}) {
                if (real && metric != METRIC_RAYCOST)
                    continue;
                std::unique_ptr<RoundGate> gate;
                if (metric == METRIC_RAYCOST) {
                    if (guided)
                        continue;
                    gate.reset(MakeGate(target, g_target[target], fit, C_TRAV, C_INT, false, 3));
                    auto &work = gateWork(*gate, target);
                    work.allocatedNodes = 4 * tris.size() + 8;
                    work.bvhNode = static_cast<tinybvh::BVH::BVHNode *>(
                        tinybvh::malloc64(work.allocatedNodes * sizeof(*work.bvhNode)));
                }
                GeometryFilter filter;
                if (metric == METRIC_EPO)
                    AuditGeometry(tris, true, filter);
                Optimizer::Settings s;
                s.verbose = false;
                if (guided) {
                    s.epoGate = metric == METRIC_EPO;
                    s.epoGuide = s.epoGate ? 1.f : 0.f;
                }
                s.epoGuideRes = 12;
                s.rounds = real ? 0 : 2;
                s.reinsertIters = 4;
                s.treeletSize = 5;
                s.treeletSizeTop = 6;
                s.exactBottomSize = real ? 0 : 7;
                EffortSet user;
                user.rounds = user.reinsert = user.treelet = user.exact = true;
                for (unsigned c = real ? 1 : 0; c < 2; c++) {
                    tinybvh::BVH tree;
                    PrePass pre;
                    pre.on=real;
                    pre.quiet=true;
                    CandidateStats stats{};
                    PrepareCandidate(tree, tris, c, s, g_target[target], stats, filter, pre,
                                     C_TRAV, C_INT, gate.get(), real ? PROF_FAST : PROF_EXTREME,
                                     metric, false, false, user);
                    emit(stats.rung);
                    emit(stats.sahPost);
                    emit(stats.epoPost);
                    emit(stats.depth);
                    emit(tree.usedNodes);
                    emit(tree.idxCount);
                    for (unsigned i = 0; i < tree.usedNodes; i++) {
                        if (i == 1)
                            continue;
                        const auto &n = tree.bvhNode[i];
                        for (int k = 0; k < 3; k++)
                            emit(n.aabbMin[k]);
                        for (int k = 0; k < 3; k++)
                            emit(n.aabbMax[k]);
                        emit(n.leftFirst);
                        emit(n.triCount);
                    }
                    for (unsigned i = 0; i < tree.idxCount; i++)
                        emit(tree.primIdx[i]);
                }
            }
    }
}
int main(int argc, char **argv) {
    std::vector<bvhvec4> small, real;
    if (argc != 4 || !LoadMesh(argv[1], small) || !LoadMesh(argv[3], real))
        return 1;
    out.open(argv[2], std::ios::binary);
    run(small, false);
    run(real, true);
    return out ? 0 : 2;
}
