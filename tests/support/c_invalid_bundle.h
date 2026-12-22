// A scalar failure leaves completed lanes visible. WiVeC only copies back
// after traversal and dispatches mixed-octant packets through single rays.
static void bundle_status(FILE *out, int32_t result)
{
    fwrite(&result, 4, 1, out);
    if (result < 0) protocol_message(out, tbvh_get_last_error());
}

static void check_invalid_bundle(FILE *out)
{
    _Alignas(16) float vertices[192 * 4] = {0};
    single_mesh(vertices, 4, 0);
    tbvh_geometry g = {vertices, 192, 0, NULL, 64};
    tbvh_bvh *cpu, *top;
    tbvh_instance item;
    tbvh_instance_init(&item, 0);
    if (tbvh_create(TBVH_LAYOUT_BVH4_CPU, NULL, &cpu) ||
        tbvh_build(cpu, &g, TBVH_QUALITY_DEFAULT) ||
        tbvh_create(TBVH_LAYOUT_BVH, NULL, &top) ||
        tbvh_build_tlas(top, &item, 1, &cpu, 1)) abort();

    const int bad_lanes[] = {0, 7, 8, 35, 63, 64}; // final pass checks recovery
    const uint32_t nan_bits = 0x7fc01234;
    for (int layout = 0; layout < 2; ++layout)
        for (int loose = 0; loose < 2; ++loose)
            for (int p = 0; p < 6; ++p) {
                tbvh_bvh *tree = layout ? top : cpu;
                _Alignas(64) tbvh_ray rays[64];
                uint8_t flags[64];
                for (int i = 0; i < 64; ++i) {
                    tbvh_ray *r = &rays[i];
                    tbvh_ray_init(r, (i % 8) + .25f, (i / 8) + .25f, 3,
                        loose && (i & 1) ? -.03125f : .03125f, .03125f, -1,
                        i % 3 == 1 ? .5f : 4.f);
                    r->hit.u = .875f;
                    r->hit.v = .125f;
                    r->hit.prim = 1000 + i;
                    r->hit.inst = 2000 + i;
                    flags[i] = i % 3 == 1;
                    if (i == bad_lanes[p]) memcpy(&r->hit.t, &nan_bits, 4);
                }
                bundle_status(out, tbvh_is_occluded_bundle(tree, rays, flags));
                fwrite(flags, 1, 64, out);
                bundle_status(out, tbvh_intersect_bundle(tree, rays));
                for (int i = 0; i < 64; ++i) {
                    fwrite(&rays[i].hit.t, 4, 1, out);
                    fwrite(&rays[i].hit.u, 4, 1, out);
                    fwrite(&rays[i].hit.v, 4, 1, out);
                    fwrite(&rays[i].hit.prim, 4, 1, out);
                    fwrite(&rays[i].hit.inst, 4, 1, out);
                }
            }
    tbvh_destroy(top);
    tbvh_destroy(cpu);
}
