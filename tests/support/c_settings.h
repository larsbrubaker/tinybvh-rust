// C11 driver for TinyBVH's versioned settings record.
#include <stdlib.h>
#include <string.h>

static void settings_readback(FILE *out, tbvh_bvh *tree)
{
    tbvh_build_settings actual;
    if (tbvh_get_build_settings(tree, &actual) != TBVH_SUCCESS) abort();
    fwrite(&actual, sizeof(actual), 1, out);
}

static void check_settings(FILE *out)
{
    tbvh_build_settings defaults;
    tbvh_build_settings_default(&defaults);
    fwrite(&defaults, sizeof(defaults), 1, out);
    const tbvh_layout layouts[] = { TBVH_LAYOUT_BVH, TBVH_LAYOUT_BVH_DOUBLE };
    for (unsigned p = 0; p < 2; ++p) {
        tbvh_bvh *tree = NULL;
        if (tbvh_create(layouts[p], NULL, &tree) != TBVH_SUCCESS) abort();
        settings_readback(out, tree);
        for (uint32_t mask = 0; mask < (1u << 14); ++mask) {
            tbvh_build_settings s = defaults;
            s.struct_size += 4;
            s.flags = mask | (1u << 31);
            s.min_spatial_overlap = -0.0f;
            s.presplit_factor = 0.875f;
            s.bonsai_grid_prims = 73;
            s.bonsai_prune_factor = 0.625f;
            s.bonsai_top_tree = mask % 4;
            s.optimize_iterations = UINT32_MAX - mask;
            s.c_int = 1.625f;
            s.c_trav = 0.9375f;
            s.hq_bins = 2 + mask % 127;
            s.hq_leaf_prims = mask;
            if (tbvh_set_build_settings(tree, &s) != TBVH_SUCCESS) abort();
            settings_readback(out, tree);
        }
        for (unsigned mode = 0; mode < 4; ++mode) {
            tbvh_build_settings s = defaults;
            if (mode == 0) --s.struct_size;
            if (mode <= 1) s.hq_bins = 1;
            if (mode == 2) s.hq_bins = 129;
            s.bonsai_top_tree = 4;
            uint32_t code = tbvh_set_build_settings(tree, &s);
            fwrite(&code, sizeof(code), 1, out);
            const char *message = tbvh_get_last_error();
            fwrite(message, 1, strlen(message) + 1, out);
            settings_readback(out, tree);
        }
        tbvh_destroy(tree);
    }
}
