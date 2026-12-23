// Only actual fragments count toward the 50,000 worker threshold. The
// allocation for the initial 25,000 triangles has room for 56,250.
typedef struct {
    tbvh_context base;
    void *live[48];
    int deny, next;
} split_arena;

static void *split_request(size_t size, void *user) {
    split_arena *a = user;
    int i = a->next++;
    if (i >= 48 || size > UINT32_MAX - 10000) abort();
    if (i >= 2) event(10000 + (uint32_t)size);
    if (i == a->deny) return NULL;
    return a->live[i] = a->base.alloc(size, a->base.userdata);
}
static void split_release(void *ptr, void *user) {
    split_arena *a = user;
    for (int i=0; i<a->next; ++i) if (ptr && ptr == a->live[i]) {
        if (a->deny < 0) event(500+i);
        a->base.release(ptr,a->base.userdata);
        a->live[i] = NULL;
        return;
    }
    abort();
}

static void presplit_cases(int wide) {
    for (int i=0;i<25000;++i) for (int k=0;k<3;++k) {
        int j = 3*i+k;
        pointsd[j][0] = points[j][0] = i%2+3*(k==1);
        pointsd[j][1] = points[j][1] = k==2;
        pointsd[j][2] = points[j][2] = ((i*37)%5000)*4;
    }
    // Refuse priorities, per-piece counts, the counter or each sweep request.
    for (int hp=0;hp<2;++hp) for (int deny=hp ? 7 : 5;deny<=(hp ? 11 : 17);++deny) {
        split_arena a = {0};
        a.deny = deny==(hp ? 11 : 17) ? -1 : deny;
        tbvh_context_default(&a.base);
        tbvh_context ctx = {split_request,split_release,enqueue,drain,reverse,&a};
        tbvh_bvh *h;
        check(tbvh_create(wide ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH,&ctx,&h));
        for (int step=0;step<(hp ? 3 : 5);++step) {
            const int n = hp && step==2 ? 1 : step==1 || step==2 ? 24998 : 25000;
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags = TBVH_BUILD_PRESPLIT | TBVH_BUILD_THREADED;
            if (hp) {
                s.flags |= TBVH_BUILD_HPLOC | TBVH_BUILD_PRESPLIT_POST_PASS;
                if (step) s.flags &= ~TBVH_BUILD_PRESPLIT;
            } else if (step==0 || step==2 || step==4) s.flags |= TBVH_BUILD_FULL_SWEEP;
            if (step>=2) s.flags |= TBVH_BUILD_PRESPLIT_POST_PASS;
            s.presplit_factor = 1.25f;
            s.c_trav = 32;
            s.c_int = 1;
            check(tbvh_set_build_settings(h,&s));
            tbvh_geometry g = {points[0],3*n,sizeof points[0],NULL,n};
            tbvh_geometryd gd = {pointsd[0],3*n,sizeof pointsd[0],NULL,n};
            tbvh_result r = wide ? tbvh_buildd(h,&gd,TBVH_QUALITY_DEFAULT)
                                 : tbvh_build(h,&g,TBVH_QUALITY_DEFAULT);
            event(UINT32_MAX);
            tbvh_info info;
            if (a.deny >= 0) {
                if (r != TBVH_ERROR_OUT_OF_MEMORY || a.next != deny+1) abort();
                rejected(r);
                event(tbvh_get_layout(h));
                rejected(tbvh_get_info(h,&info));
                break;
            }
            check(r);
            check(tbvh_get_info(h,&info));
            event(info.flags);
            event((uint32_t)info.prim_count);
            event((uint32_t)info.index_count);
            event((uint32_t)info.node_count);
            for (int j=0;j<2;++j) {
                const void *data;
                size_t bytes;
                check(tbvh_get_buffer(h,(tbvh_buffer)(j*2),&data,&bytes));
                if (data != a.live[2+j]) abort();
                if (j) emit(data,bytes);
                else {
                    size_t stride = wide ? 64 : 32;
                    emit(data,stride);
                    emit((const unsigned char*)data+2*stride,bytes-2*stride);
                }
            }
        }
        tbvh_destroy(h);
        if (a.live[0] || a.live[1] || front || back) abort();
        for (int i=2;i<a.next;++i) if (a.live[i]) {
            if (a.deny < 0) abort();
            split_release(a.live[i],&a);
        }
        event(104);
    }
}

static void spatial_cases(int wide) {
    for (int i=0;i<N;++i) for (int k=0;k<3;++k) {
        int j = 3*i+k;
        pointsd[j][0] = points[j][0] = k==1;
        pointsd[j][1] = points[j][1] = k==2;
        pointsd[j][2] = points[j][2] = 2*i;
    }
    for (int deny=2;deny<=14;++deny) {
        split_arena a = {0};
        a.deny = deny==14 ? -1 : deny;
        tbvh_context_default(&a.base);
        tbvh_context ctx = {split_request,split_release,enqueue,drain,reverse,&a};
        tbvh_bvh *h;
        check(tbvh_create(wide ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH,&ctx,&h));
        const int counts[] = {N, 5, 3, 7};
        for (int step=0;step<4;++step) {
            int n = counts[step];
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags = TBVH_BUILD_THREADED;
            s.hq_leaf_prims = step==2 ? 3 : 1;
            check(tbvh_set_build_settings(h,&s));
            tbvh_geometry g = {points[0],3*n,sizeof points[0],NULL,n};
            tbvh_geometryd gd = {pointsd[0],3*n,sizeof pointsd[0],NULL,n};
            tbvh_result r = wide ? tbvh_buildd(h,&gd,TBVH_QUALITY_HIGH)
                                 : tbvh_build(h,&g,TBVH_QUALITY_HIGH);
            event(UINT32_MAX);
            tbvh_info info;
            if (a.deny >= 0) {
                if (r != TBVH_ERROR_OUT_OF_MEMORY || a.next != deny+1) abort();
                rejected(r);
                event(tbvh_get_layout(h));
                rejected(tbvh_get_info(h,&info));
                break;
            }
            check(r);
            check(tbvh_get_info(h,&info));
            event(info.flags);
            event((uint32_t)info.prim_count);
            event((uint32_t)info.index_count);
            event((uint32_t)info.node_count);
            for (int j=0;j<2;++j) {
                const void *data;
                size_t bytes;
                check(tbvh_get_buffer(h,(tbvh_buffer)(j*2),&data,&bytes));
                int slot=0;
                while (slot<a.next && data!=a.live[slot]) ++slot;
                if (slot==a.next) abort();
                event(slot);
                if (j) emit(data,bytes);
                else {
                    size_t stride = wide ? 64 : 32;
                    emit(data,stride);
                    emit((const unsigned char*)data+2*stride,bytes-2*stride);
                }
            }
        }
        tbvh_destroy(h);
        if (a.live[0] || a.live[1] || front || back) abort();
        for (int i=2;i<a.next;++i) if (a.live[i]) {
            if (a.deny < 0) abort();
            split_release(a.live[i],&a);
        }
        event(104);
    }
}
