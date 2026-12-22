#include "c_single_discard.h"

// CheckGeometry runs before the quality and layout checks. Keep every
// buffer addressable even when the count, stride or corner is rejected.
static void reject_single(FILE *out, tbvh_bvh *h, tbvh_geometry g)
{
    const tbvh_result code = tbvh_build(h, &g, TBVH_QUALITY_QUICK);
    if (code != TBVH_ERROR_INVALID_ARGUMENT) abort();
    protocol_status(out, code);
}

static void check_single_invalid(FILE *out)
{
    tbvh_bvh *h;
    if (tbvh_create(TBVH_LAYOUT_BVH4_CPU, NULL, &h) != TBVH_SUCCESS) abort();
    _Alignas(16) float vertices[32] = {0};
    uint32_t indices[] = {0,1,2,2,3,0};
    tbvh_geometry g = {NULL, 4, 8, NULL, 0};
    reject_single(out, h, g);
    g.vertices = vertices + 2;
    reject_single(out, h, g);
    g.vertices = vertices;
    reject_single(out, h, g);
    g.vertex_stride = 24;
    reject_single(out, h, g);
    g.vertex_stride = 0;
    g.vertex_count = 2;
    reject_single(out, h, g);
    g.vertex_count = 4;
    g.prim_count = UINT32_MAX;
    reject_single(out, h, g);
    g.indices = indices;
    g.prim_count = 0;
    reject_single(out, h, g);
    g.prim_count = 2;
    g.vertex_count = 0;
    reject_single(out, h, g);
    g.vertex_count = 4;
    for (int i = 5; i >= 0; --i) {
        indices[i] = i % 2 ? UINT32_MAX : 4;
        reject_single(out, h, g);
    }
    tbvh_destroy(h);
    check_single_discard(out);
}
