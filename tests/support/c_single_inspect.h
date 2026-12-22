// Cross-check the transition before recording the common info and buffer
// stream. The final quick attempts on packed layouts must keep a built tree.
static void check_single_state(FILE *out, tbvh_bvh *h, int built)
{
    tbvh_info info;
    if (tbvh_get_info(h, &info) != TBVH_SUCCESS) abort();
    if ((info.flags & TBVH_INFO_DOUBLE) || !!(info.flags & TBVH_INFO_BUILT) != built) abort();
    if (built && (!info.node_count || !info.prim_count || info.index_count < info.prim_count)) abort();
    if (!built && (info.node_count || info.prim_count || info.index_count)) abort();
    check_inspect(out, h);
}

static void check_single_fresh(FILE *out, tbvh_bvh *h)
{
    check_single_state(out, h, 0);
}

static void check_single_inspect(FILE *out, tbvh_bvh *h)
{
    check_single_state(out, h, 1);
}
