#include "common/bvhopt_field.h"
#include <chrono>
#include <algorithm>
#include <string>
#include <memory>
static std::ofstream out;
template <class T> void emit(T x) { out.write((char *)&x, sizeof(x)); }
static bool tracingRounds = false;
static void traceRound(uint32_t round, uint32_t seed, bool stochastic, float cost) {
    emit(round);
    emit(seed);
    emit(uint32_t(stochastic));
    emit(cost);
}
static void traceMove(uint32_t id, uint32_t x, uint32_t y, double delta, uint32_t action) {
    if (tracingRounds)
        return;
    emit(id);
    emit(x);
    emit(y);
    emit(delta);
    emit(action);
}
// Expose state to the probe without modifying the optimizer methods.
#define private public
#include FIELD
#undef private
static void vec(bvhvec3 v) {
    for (int k = 0; k < 3; k++)
        emit(v[k]);
}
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
static void run(std::vector<bvhvec4> &input, bool filtered, bool rebuild, unsigned single,
                float weight, bool explode) {
    GeometryFilter filter;
    if (filtered)
        AuditGeometry(input, true, filter);
    tinybvh::BVH original;
    original.settings.binnedBVH = true;
    original.settings.useSpatialSplits = !single;
    original.settings.keepSplitting = false;
    if (filtered)
        original.Build(tinybvh::bvhvec4slice(input.data(), input.size(), sizeof(bvhvec4)),
                       filter.vertIdx.data(), filter.keep.size());
    else
        original.Build(input.data(), input.size() / 3);
    if (single > 1) {
        // A right spine with alternating single and multi-reference leaves.
        // Its final leaf also requires a second repair after explosion.
        auto bounds = original.bvhNode[0];
        unsigned base = 0;
        original.bvhNode[1] = {};
        for (unsigned i = 0; i < single; i++) {
            auto &node = original.bvhNode[i == 0 ? 0 : 2 * i + 1];
            node = bounds;
            node.leftFirst = 2 * i + 2;
            node.triCount = 0;
            auto &leaf = original.bvhNode[node.leftFirst];
            leaf = bounds;
            leaf.leftFirst = base;
            leaf.triCount = 1 + i % 2;
            base += leaf.triCount;
        }
        auto &tail = original.bvhNode[2 * single + 1];
        tail = bounds;
        tail.leftFirst = base;
        tail.triCount = original.triCount - base;
        original.usedNodes = 2 * single + 2;
    } else if (single) {
        original.bvhNode[0].leftFirst = 0;
        original.bvhNode[0].triCount = original.triCount;
        original.usedNodes = 2;
        original.bvhNode[1] = {};
    }
    if (rebuild) {
        PrePass pre;
        pre.quiet = true;
        RebuildSubtrees(original, pre);
    }
    tinybvh::BVH_Verbose b;
    b.ConvertFrom(original);
    b.c_int = 1.75f;
    b.c_trav = 0.875f;
    Optimizer::Settings s;
    s.epoGuide = weight;
    s.epoGuideRes = 12;
    s.maxDepth = 16;
    s.verbose = false;
    s.treeletSize = input.size() > 1000 ? 4 : 6;
    s.treeletSizeTop = input.size() > 1000 ? 5 : 8;
    s.agglomSize = input.size() > 1000 ? 0 : 12;
    Optimizer opt(b, s);
    auto vertIdx = original.vertIdx;
    std::vector<Optimizer::Ref> refs(b.idxCount);
    emit(b.usedNodes);
    emit(b.idxCount);
    for (uint32_t i = 0; i < b.usedNodes; i++) {
        auto &n = original.bvhNode[i];
        vec(n.aabbMin);
        vec(n.aabbMax);
        emit(n.leftFirst);
        emit(n.triCount);
        for (uint32_t j = 0; j < n.triCount; j++) {
            auto k = n.leftFirst + j;
            refs[k] = RecoverRef(b.verts, vertIdx, b.primIdx[k], n.aabbMin, n.aabbMax);
        }
    }
    for (auto &r : refs) {
        vec(r.bmin);
        vec(r.bmax);
        emit(r.primIdx);
    }
    // Run the complete optimizer separately. ConvertFrom borrows the primitive array.
    tracingRounds = true;
    RaySet fit;
    // CountBinarySteps and CountWideSteps read dense primitive ids directly.
    // Give the gate the physically retained triangles for indexed fixtures.
    std::vector<bvhvec4> retained;
    for (auto id : filter.vertIdx)
        retained.push_back(input[id]);
    auto &geometry = filtered ? retained : input;
    if (single != 1) {
        tinybvh::BVH seed;
        seed.settings.bonsaiTopTree = tinybvh::BONSAI_TOP_CHEAPEST;
        seed.Build(geometry.data(), geometry.size() / 3);
        GenerateRays(seed, 257, s.seed ^ 0x9E3779B9u, fit);
    }
    emit(uint32_t(fit.Count()));
    for (size_t i = 0; i < fit.Count(); i++) {
        vec(fit.O[i]);
        vec(fit.D[i]);
    }
    for (unsigned mode = 0; mode < (single == 1 ? 1u : 4u + TGT_COUNT); mode++) {
        if (input.size() > 1000 && (mode == 1 || mode == 2))
            continue;
        auto settings = s;
        settings.fast = mode == 3;
        settings.fastMu = 3;
        settings.seed = mode == 1 ? 0u : 0x12345678u;
        settings.explodeLeaves = explode;
        settings.rounds = (mode == 0 || mode == 3) ? 3 : 6;
        settings.epoGate = mode == 1 || mode == 2;
        settings.gatePatience = 2;
        settings.anneal = mode == 2 ? 0 : 0.0125f;
        settings.reinsertIters = mode == 2 ? 0 : 4;
        settings.treeletSweeps = mode == 2 ? 0 : 2;
        settings.rebuildMin = 8;
        settings.rebuildMax = 80;
        settings.rebuildAttempts = 3;
        settings.rebuildSubtrees = mode == 2 ? 0 : 6;
        settings.unsplitRefs = mode != 2;
        settings.exactBottomSize = 7;
        std::unique_ptr<RoundGate> gate;
        if (mode >= 4) {
            const uint32_t target = mode - 4;
            settings.rounds = 3;
            settings.maxLeafPrims = g_target[target].leafPrims ? g_target[target].leafPrims : 4;
            settings.fast = (target % 2) == 1;
            gate.reset(MakeGate(target, g_target[target], fit, b.c_trav, b.c_int, false, 3));
            auto &work = gateWork(*gate, target);
            work.allocatedNodes = 2 * b.idxCount + 8;
            work.bvhNode = static_cast<tinybvh::BVH::BVHNode *>(
                tinybvh::malloc64(work.allocatedNodes * sizeof(*work.bvhNode)));
        }
        auto boxes = refs;
        tinybvh::BVH_Verbose trial;
        // The prepass can use slot 1. Compact writes a reserved slot in
        // addition to all live nodes. Supply room through the allocator
        // without changing usedNodes, links, or optimizer decisions.
        if (rebuild)
            trial.context.malloc = [](size_t bytes, void *) {
                return tinybvh::malloc64(bytes + sizeof(Optimizer::Node));
            };
        trial.ConvertFrom(original);
        trial.c_int = b.c_int;
        trial.c_trav = b.c_trav;
        Optimizer optimizer(trial, settings);
        optimizer.SetGate(gate.get());
        if (gate && filtered)
            trial.verts = tinybvh::bvhvec4slice(retained.data(), retained.size(), sizeof(bvhvec4));
        optimizer.Run(boxes.data(), gate && filtered ? nullptr : vertIdx);
        if (single == 1) {
            // The early return precedes the entry metric and final passes.
            emit(trial.SAHCost());
            emit(UINT32_MAX);
        }
        emit(UINT32_MAX);
        emit(trial.SAHCost());
        emit(trial.idxCount);
        for (unsigned j = 0; j < trial.idxCount; ++j)
            emit(trial.primIdx[j]);
        emit(trial.usedNodes);
        std::vector<unsigned> stack{0};
        while (!stack.empty()) {
            auto j = stack.back();
            stack.pop_back();
            auto &n = trial.bvhNode[j];
            emit(j);
            vec(n.aabbMin);
            vec(n.aabbMax);
            emit(n.parent);
            emit(n.left);
            emit(n.right);
            emit(n.firstTri);
            emit(n.triCount);
            if (!n.isLeaf()) {
                stack.push_back(n.right);
                stack.push_back(n.left);
            }
        }
        for (unsigned j = 0; j < refs.size(); ++j)
            original.primIdx[j] = refs[j].primIdx;
    }
    tracingRounds = false;
    const uint32_t cap = 2 * b.idxCount + 8;
    if (b.allocatedNodes < cap) {
        auto grown = (Optimizer::Node *)tinybvh::malloc64(cap * sizeof(Optimizer::Node));
        memset(grown, 0, cap * sizeof(Optimizer::Node));
        memcpy(grown, b.bvhNode, b.usedNodes * sizeof(Optimizer::Node));
        tinybvh::free64(b.bvhNode);
        b.bvhNode = grown;
        b.allocatedNodes = cap;
    }
    std::vector<uint32_t> counts(cap), order(cap), work(cap), workI(cap), height(cap), depth(cap);
    std::vector<float> costs(cap), own(cap), workF(cap), workO(cap);
    Optimizer::State st{};
    st.subCost = costs.data();
    st.refCount = counts.data();
    st.order = order.data();
    st.ownArea = own.data();
    st.height = height.data();
    st.depth = depth.data();
    st.vertIdx = vertIdx;
    st.work = work.data();
    st.workF = workF.data();
    st.workI = workI.data();
    st.workO = workO.data();
    st.seed = s.seed;
    st.primArea = opt.OptExPrimAreaSum(vertIdx);
    st.rootArea = SurfaceArea(b.bvhNode[0].aabbMin, b.bvhNode[0].aabbMax);
    if (weight > 0) {
        opt.field.Build(b.verts, vertIdx, b.triCount, b.bvhNode[0].aabbMin, b.bvhNode[0].aabbMax,
                        s.epoGuideRes);
        st.lambda = weight * (wEPO * st.rootArea) / ((1.0f - wEPO) * st.primArea);
    }
    emit(st.primArea);
    emit(st.lambda);
    emit(opt.EnforceDepth(st));
    opt.OptExComputeCosts(st);
    if (explode)
        opt.OptExExplode(refs.data(), st);
    emit(explode ? opt.EnforceDepth(st) : 0u);
    std::vector<float> tc(4096), to(4096);
    std::vector<uint32_t> tp(4096), th(4096);
    std::vector<bvhvec3> tmin(4096), tmax(4096);
    st.tCost = tc.data();
    st.tOwn = to.data();
    st.tPart = tp.data();
    st.tHgt = th.data();
    st.tMin = tmin.data();
    st.tMax = tmax.data();
    opt.RefreshOwnArea(st);
    opt.refs = refs.data();
    for (int pass = 0; pass < 11; pass++) {
        if (pass >= 8) {
            if (pass == 8)
                opt.OptExUnsplit(st);
            else if (pass == 9) {
                s.exactBottomSize = 8;
                s.maxLeafPrims = 4;
                opt.OptExExactBottom(s, st);
            } else
                opt.OptExCollapse(4, st);
            opt.OptExCompactRefs();
            if (opt.holes) {
                b.Compact();
                opt.holes = false;
            }
            opt.RefreshOwnArea(st);
            emit(b.idxCount);
            for (uint32_t i = 0; i < b.idxCount; i++) {
                emit(b.primIdx[i]);
                emit(refs[i].primIdx);
                vec(refs[i].bmin);
                vec(refs[i].bmax);
            }
        } else if (pass >= 6) {
            s.rebuildMin = 8;
            s.rebuildMax = 80;
            s.rebuildAttempts = 4;
            s.rebuildSubtrees = 12;
            opt.OptExRebuildSubtrees(s, st, pass == 6 ? 2.f : 0.f);
        } else if (pass >= 3) {
            opt.OptimizeSerial(pass == 3 ? 5 : 8, pass != 5, pass == 4, 0x315acbf1u,
                               pass == 4 ? 1.5f : 0.0f);
            emit(UINT32_MAX);
            emit(opt.lastAnnealed);
            emit(opt.lastUphill);
            emit(opt.EnforceDepth(st));
        }
        if (pass == 1 || pass == 2)
            opt.OptExTreeletSweep(s, st, pass == 1 ? 2.0f : 0.0f);
        opt.OptExComputeCosts(st);
        emit(b.usedNodes);
        emit(st.orderCount);
        for (uint32_t i = 0; i < st.orderCount; i++)
            emit(order[i]);
        for (uint32_t i = 0; i < b.usedNodes; i++) {
            auto &n = b.bvhNode[i];
            vec(n.aabbMin);
            vec(n.aabbMax);
            emit(n.parent);
            emit(n.left);
            emit(n.right);
            emit(n.firstTri);
            emit(n.triCount);
            emit(costs[i]);
            emit(own[i]);
            emit(counts[i]);
            emit(height[i]);
            emit(depth[i]);
        }
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 1;
    std::vector<bvhvec4> small, real;
    if (!LoadMesh(argv[1], small) || !LoadMesh(argv[2], real))
        return 2;
    out.open(argv[3], std::ios::binary);
    run(small, false, false, true, 0, true);
    run(small, false, false, true, 1, true);
    run(small, true, false, false, 0.5f, false);
    run(small, true, false, false, 0.5f, true);
    run(small, false, true, false, 1, true);
    run(real, false, false, false, 0.5f, true);
    run(small, false, false, 24, 0.5f, false);
    run(small, false, false, 24, 0.5f, true);
    return out ? 0 : 3;
}
