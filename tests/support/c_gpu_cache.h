// Native GPU uploads and conversions from a binary file with geometry.
// Static load releases the intermediate hierarchy in both paths.
static void check_gpu_cache(FILE *out)
{
    const tbvh_layout layouts[] = {TBVH_LAYOUT_BVH_GPU, TBVH_LAYOUT_BVH4_GPU,
        TBVH_LAYOUT_BVH8_CWBVH, TBVH_LAYOUT_BVH4_AMD_HW, TBVH_LAYOUT_CWBVH8_AMD_HW};
    _Alignas(16) float vertices[192 * 4] = {0};
    single_mesh(vertices,4,0);
    uint32_t indices[192];
    for (int i=0; i<192; ++i) indices[i] = (63-i/3)*3+i%3;
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags &= ~TBVH_BUILD_THREADED;
    s.hq_bins = 12;
    s.optimize_iterations = 7;
    s.c_trav = 1.5f;
    s.c_int = 1.25f;
    for (int indexed=0; indexed<2; ++indexed) {
        tbvh_geometry g = {vertices,192,0,indexed ? indices : NULL,64};
        for (int i=0;i<5;++i) {
            const char *file = "gpu-protocol.cache";
            tbvh_bvh *tree;
            if (tbvh_create(i ? layouts[i] : TBVH_LAYOUT_BVH,NULL,&tree)) abort();
            if (tbvh_set_build_settings(tree,&s) || tbvh_build(tree,&g,TBVH_QUALITY_DEFAULT)) abort();
            cache_record_file(out,file,tree);
            tbvh_destroy(tree);
            char rust[64];
            snprintf(rust,sizeof(rust),"rust-gpu-%d-%d.cache",indexed,i);
            for (int j=i; j<(i ? i+1 : 5); ++j) {
                if (tbvh_create(layouts[j],NULL,&tree)) abort();
                if (tbvh_load(tree,file,NULL)) abort();
                layout_snapshot(out,tree,64);
                settings_readback(out,tree);
                g.prim_count=63;
                maintenance_result(out,tbvh_load(tree,file,&g));
                g.prim_count=64;
                layout_snapshot(out,tree,8);
                if (tbvh_load(tree,rust,&g)) abort();
                layout_snapshot(out,tree,64);
                settings_readback(out,tree);
                maintenance_result(out,tbvh_optimize(tree,1));
                int32_t layout=tbvh_get_layout(tree);
                fwrite(&layout,4,1,out);
                tbvh_destroy(tree);
            }
            if (remove(file) || remove(rust)) abort();
        }
    }
}
