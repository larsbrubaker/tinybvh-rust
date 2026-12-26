#define C_INT 1.0f
#define C_TRAV 1.2f
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <fstream>
#include <thread>
#include <vector>
using namespace tinybvh;
#define RRS_SIZE 256
#define RRS_INTERIOR 1
#define RRS_OBJECT 2
bvhvec4 *tris = nullptr;
int triCount = 0;
#define CALCULATE_EPO
#include OPTIMIZER
#include "optimizer_hploc.h"
int main(int argc, char **argv) {
    if (argc == 4) {
        AddMesh(argv[1]);
        AddMesh(argv[2], 1);
        std::ofstream out(argv[3],std::ios::binary);
        out.write((char*)tris,48*triCount);
        tinybvh::free64(tris);
        delete[] rayset;
        out.close();
        return out ? 0 : 1;
    }
    if (argc != 3 && argc != 5 && argc != 6)
        return 1;
    FILE *out = fopen(argv[2], "wb");
    if (!out)
        return 2;
    auto emit = [&](auto x) {
        if (fwrite(&x, sizeof(x), 1, out) != 1)
            abort();
    };
    // Constructor argument order differs between Clang and GCC.
    uint32_t seed = 0x123456;
    emit(tinybvh_rndvec3(seed).x);
    volatile float a = 1.0f + 0x1p-23f, b = 1.0f - 0x1p-23f;
    emit(uint32_t(tinybvh_fma(a, b, -1.f) != 0.f));
    AddMesh(argv[1]);
    for (int mode : {RRS_INTERIOR, RRS_OBJECT}) {
        RepresentativeRays(mode);
        for (int i = 0; i < RRS_SIZE; i++) {
            for (int j = 0; j < 3; j++)
                emit(rayset[i].O[j]);
            for (int j = 0; j < 3; j++)
                emit(rayset[i].D[j]);
        }
        BVH bvh;
        // Match --scalar in the serialized policy as well as the compiled
        // kernel. TINYBVH_NO_SIMD alone leaves this preference enabled.
        bvh.settings.useSIMDifavailable = false;
        bvh.settings.useSpatialSplits = true;
        for (int bins : {0, 16, 17, 67, 255}) {
            if (bins) {
                bvh.settings.binnedBVH = true;
                bvh.settings.minSpatialOverlap = 1e-3f;
                bvh.settings.spatialSkipSmallestAxis = false;
                bvh.hqbvhbins = bins / 2;
                bvh.hqbvhoddeven = bins % 2;
            }
            bvh.Build(tris, triCount);
            if (argc >= 5 && bins == 16 && mode == RRS_INTERIOR) {
                if (!bvh.Save(argv[3])) return 3;
                BVH resumed;
                if (!resumed.Load(argv[3], tris, triCount)) return 4;
                BVH_Verbose verbose;
                verbose.ConvertFrom(resumed);
                verbose.Optimize(1, false, true);
                resumed.ConvertFrom(verbose, false);
                if (!resumed.Save(argv[4])) return 5;
            }
            for (int stage = 1; stage <= (bins == 67 ? 2 : 1); stage++) {
                if (stage == 2) {
                    BVH_Verbose verbose;
                    verbose.ConvertFrom(bvh);
                    verbose.Optimize(1, false, true);
                    bvh.ConvertFrom(verbose, false);
                }
                emit(bvh.SAHCost());
                emit(bvhcost(bvh));
                emit(RRSTraceCost(&bvh));
                for (int i = 0; i < RRS_SIZE; i++) {
                    Ray r = rayset[i];
                    emit(int(bvh.Intersect(r)));
                    emit(r.hit.t);
                    emit(r.hit.u);
                    emit(r.hit.v);
                    emit(r.hit.prim);
                }
            }
        }
    }
    // PrepareBuild counts every presplit fragment, unlike PrepareHQBuild.
    for (bool sweep : {false, true}) {
        BVH tree;
        tree.settings.usePresplitting = true;
        tree.settings.useFullSweep = sweep;
        tree.Build(tris, triCount);
        emit(tree.triCount);
        emit(tree.EPOCost());
    }
    // Stage 3, using the most recent (object) rayset. Compare the exact
    // work of RRSTraceTimeCPU, since the timer itself is nondeterministic.
    for (int variant = 0; variant < (argc==6 ? 5 : 4); ++variant) {
        BVH bvh;
        bvh.settings.enableThreading = false;
        bvh.settings.useFullSweep = variant == 0;
        if (variant == 4) {
            hplocInput(bvh,argv[5]);
            emit(bvh.usedNodes);
            for (uint32_t i=0; i<bvh.usedNodes; i++) if (i!=1) {
                const auto& node=bvh.bvhNode[i];
                emit(node.aabbMin); emit(node.leftFirst);
                emit(node.aabbMax); emit(node.triCount);
            }
            for (int i=0;i<triCount;i++) emit(bvh.primIdx[i]);
        } else if (variant < 2)
            bvh.Build(tris, triCount);
        else {
            bvh.hqbvhbins = variant == 2 ? 8 : 32;
            bvh.BuildHQ(tris, triCount);
        }
        auto snapshot = [&] {
            emit(bvh.SAHCost());
            emit(RRSTraceCost(&bvh));
            emit(bvh.EPOCost());
            // ConvertForCPULayout splits leaves at four. Apply this to
            // the owner before making a shallow reference. Otherwise the
            // shared nodes grow but Optimize sees a stale usedNodes count.
            bvh.SplitLeafs(4);
            BVH8_CPU fastbvh;
            fastbvh.bvh8.bvh.context = fastbvh.bvh8.context = bvh.context;
            fastbvh.bvh8.bvh.ReferenceFrom(bvh);
            fastbvh.bvh8.ownBVH = false;
            fastbvh.ConvertFrom(fastbvh.bvh8);
            if (fastbvh.bvh8.bvh.usedNodes != bvh.usedNodes) {
                std::fprintf(stderr, "stale owner after conversion: %u owner nodes, %u referenced nodes\n",
                    bvh.usedNodes, fastbvh.bvh8.bvh.usedNodes);
                std::abort();
            }
            for (int i = 0; i < RRS_SIZE; i++) {
                Ray r = rayset[i];
                emit(int(fastbvh.Intersect(r)));
                emit(r.hit.t);
                emit(r.hit.u);
                emit(r.hit.v);
                emit(r.hit.prim);
            }
        };
        snapshot();
        if (variant != 2 && variant != 4) {
            bvh.Optimize(50);
            snapshot();
        }
    }
    // The browser gate requests the complete stage-one sweep. Reuse
    // the object ray set, preserving ascending order for ties.
    if (std::getenv("TINYBVH_OPTIMIZER_ORACLE")) {
        for (int bins = 16; bins <= 255; ++bins) {
            BVH bvh;
            bvh.settings.enableThreading = false;
            bvh.settings.useSpatialSplits = true;
            bvh.settings.binnedBVH = true;
            bvh.settings.minSpatialOverlap = 1e-3f;
            bvh.settings.spatialSkipSmallestAxis = false;
            bvh.hqbvhbins = bins / 2;
            bvh.hqbvhoddeven = bins % 2;
            bvh.Build(tris, triCount);
            emit(RRSTraceCost(&bvh));
        }
    }
    tinybvh::free64(tris);
    delete[] rayset;
    return fclose(out);
}
