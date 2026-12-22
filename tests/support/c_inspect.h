// Compare every named field. Slot one of a binary BVH is reserved and
// may contain indeterminate bytes, so skip exactly that 32- or 64-byte record.
static void check_inspect_quiet(FILE *out, tbvh_bvh *h)
{
    tbvh_info info;
    if (tbvh_get_info(h, &info) != TBVH_SUCCESS) abort();
    fwrite(&info.layout, 4, 1, out);
    fwrite(&info.flags, 4, 1, out);
    fwrite(&info.prim_count, 8, 1, out);
    fwrite(&info.index_count, 8, 1, out);
    fwrite(&info.node_count, 8, 1, out);
    fwrite(info.aabb_min, 8, 3, out);
    fwrite(info.aabb_max, 8, 3, out);
    for (int i = 0; i <= 2; ++i) {
        const void *data = NULL;
        size_t size = 0;
        const int32_t code = tbvh_get_buffer(h, (tbvh_buffer)i, &data, &size);
        const uint64_t bytes = size;
        fwrite(&code, 4, 1, out);
        fwrite(&bytes, 8, 1, out);
        if (code != TBVH_SUCCESS) {
            if (data || size) abort();
            const char *message = tbvh_get_last_error();
            fwrite(message, 1, strlen(message) + 1, out);
        } else if ((info.layout == TBVH_LAYOUT_BVH_DOUBLE || info.layout == TBVH_LAYOUT_BVH) &&
                   i == TBVH_BUFFER_NODES) {
            const size_t node = info.layout == TBVH_LAYOUT_BVH_DOUBLE ? 64 : 32;
            if (size < 2 * node) abort();
            fwrite(data, 1, node, out);
            fwrite((const unsigned char *)data + 2 * node, 1, size - 2 * node, out);
        } else fwrite(data, 1, size, out);
    }
}
static void check_inspect(FILE *out, tbvh_bvh *h)
{
    tbvh_set_error_callback(NULL, NULL);
    check_inspect_quiet(out, h);
    tbvh_set_error_callback(protocol_callback, out);
}
