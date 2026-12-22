// The native buffer is a byte array. Truncation may split a UTF-8 sequence.
static void check_error_bytes(FILE *out)
{
    float v[3][4] = {{0}, {1,0,0,0}, {0,1,0,0}};
    double d[3][4] = {{0}, {1,0,0,0}, {0,1,0,0}};
    tbvh_geometry g = {v[0],3,sizeof v[0],NULL,1};
    tbvh_geometryd gd = {d[0],3,sizeof d[0],NULL,1};
    for (int dbl = 0; dbl <= 1; ++dbl) {
        tbvh_bvh *h = NULL;
        if (tbvh_create(dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH,NULL,&h)) abort();
        if (dbl ? tbvh_buildd(h,&gd,TBVH_QUALITY_DEFAULT) : tbvh_build(h,&g,TBVH_QUALITY_DEFAULT)) abort();
        tbvh_set_error_callback(protocol_callback,out);
        for (int pad = 0; pad < 4; ++pad) {
#ifdef _WIN32
            if (pad == 3) continue;
#endif
            char name[640];
            memset(name,'x',301 + pad);
            name[300] = '/'; // first component too long to exist
            int size = 301 + pad;
            if (pad == 3) name[size++] = (char)0xff;
            else for (int i = 0; i < 100; ++i) {
                memcpy(name+size,"\xe2\x82\xac",3);
                size += 3;
            }
            name[size] = 0;
            protocol_status(out, dbl ? tbvh_loadd(h,name,NULL) : tbvh_load(h,name,NULL));
            protocol_status(out, tbvh_save(h,name));
            // Verify both the hit and preservation of the last error on success.
            if (dbl) {
                tbvh_rayd ray;
                tbvh_rayd_init(&ray,.25,.25,2,0,0,-1,4);
                protocol_status(out,tbvh_intersectd(h,&ray));
                fwrite(&ray.hit.t,sizeof(double),1,out);
            } else {
                tbvh_ray ray;
                tbvh_ray_init(&ray,.25,.25,2,0,0,-1,4);
                protocol_status(out,tbvh_intersect(h,&ray));
                fwrite(&ray.hit.t,sizeof(float),1,out);
            }
        }
        tbvh_set_error_callback(NULL,NULL);
        tbvh_destroy(h);
    }
}
