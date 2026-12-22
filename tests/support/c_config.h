static void check_config(FILE *out)
{
    tbvh_config c;
    tbvh_get_config(&c);
    const uint32_t fields[] = {
        c.api_version, c.version_major, c.version_minor, c.version_sub,
        c.cache_version, c.simd, c.features, c.bvh_bins, c.hq_bins_default,
        c.hq_bins_max, c.bundle_rays, c.stack_size, c.sizeof_ray, c.sizeof_rayd,
        c.sizeof_instance, c.sizeof_instanced, c.sizeof_context, c.sizeof_build_settings,
        (uint32_t)tbvh_abi_ok()
    };
    fwrite(fields, sizeof(fields), 1, out);
    for (int i = 0; i < 256; ++i) {
        const uint8_t supported = (uint8_t)tbvh_layout_supported((tbvh_layout)i);
        fwrite(&supported, 1, 1, out);
    }
}
