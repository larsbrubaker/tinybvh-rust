#include "common/bvhopt_field.h"
#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
static std::ofstream out;
template <class T> void emit(T x) { out.write((char *)&x, sizeof(x)); }
#include FIELD

int main(int argc, char **argv) {
  std::vector<bvhvec4> tris;
  if (argc != 3 || !LoadMesh(argv[1], tris))
    return 1;
  out.open(argv[2], std::ios::binary);
  for (unsigned target :
       {TGT_BVH, TGT_BVH4CPU, TGT_BVH8CWBVH, TGT_BVH4AMDHW, TGT_CWBVH8AMDHW}) {
    for (unsigned guided = 0; guided < 2; guided++)
      for (unsigned metric : {METRIC_SAH, METRIC_EPO}) {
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
        s.rounds = 2;
        s.reinsertIters = 4;
        s.treeletSize = 5;
        s.treeletSizeTop = 6;
        s.exactBottomSize = 7;
        EffortSet user;
        user.rounds = user.reinsert = user.treelet = user.exact = true;
        for (unsigned c = 0; c < 2; c++) {
          tinybvh::BVH tree;
          CandidateStats stats{};
          PrepareCandidate(tree, tris, c, s, g_target[target], stats, filter,
                           PrePass{}, C_TRAV, C_INT, nullptr, PROF_EXTREME,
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
  return out ? 0 : 2;
}
