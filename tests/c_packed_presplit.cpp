// Exercise Save and Load in a separate process on both producers' files.
#include "tiny_bvh_c.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"%d: %s %s\n", __LINE__, #x, tbvh_get_last_error()); std::abort(); } } while(0)
static tbvh_context base;
static void *zeroed(size_t size, void *) {
    void *p=base.alloc(size,base.userdata);
    return p ? std::memset(p,0,size) : nullptr;
}
static void inspect(tbvh_bvh *tree) {
    tbvh_info info{};
    CHECK(!tbvh_get_info(tree,&info));
    CHECK(std::fwrite(&info,sizeof(info),1,stdout)==1);
}
int main() {
    tbvh_context_default(&base);
    tbvh_context ctx=base;
    ctx.alloc=zeroed;
    constexpr int n=19;
    alignas(16) float v[3*n][4]{};
    double d[3*n][3]{};
    uint32_t f[3*n];
    uint64_t fd[3*n];
    for(int i=0;i<3*n;i++){
        v[i][0]=d[i][0]=2*(i/3)+(i%3==1?1.5:0.);
        v[i][1]=d[i][1]=i%3==2;
        f[i]=fd[i]=3*(n-1-i/3)+i%3;
    }
    for(auto layout:{TBVH_LAYOUT_BVH4_CPU_DOUBLE, TBVH_LAYOUT_BVH4_CPU,
        TBVH_LAYOUT_BVH8_CPU, TBVH_LAYOUT_BVH4_GPU, TBVH_LAYOUT_BVH4_AMD_HW,
        TBVH_LAYOUT_CWBVH8_AMD_HW, TBVH_LAYOUT_BVH8_CWBVH}){
        bool dbl=layout==TBVH_LAYOUT_BVH4_CPU_DOUBLE;
        for(int mode=0;mode<64;mode++){
            tbvh_geometry g={v[0],3*n,0,mode&1?f:nullptr,n};
            tbvh_geometryd gd={d[0],3*n,0,mode&1?fd:nullptr,n};
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags=TBVH_BUILD_PRESPLIT;
            if(mode&2) s.flags|=TBVH_BUILD_FULL_SWEEP;
            if(mode&4) s.flags|=TBVH_BUILD_PRESPLIT_POST_PASS;
            s.presplit_factor=1.5f;
            if(mode&16) s.c_trav=4;
            tbvh_bvh *tree;
            CHECK(!tbvh_create(layout,&ctx,&tree));
            CHECK(!tbvh_set_build_settings(tree,&s));
            CHECK(!(dbl?tbvh_buildd(tree,&gd,TBVH_QUALITY_DEFAULT):tbvh_build(tree,&g,TBVH_QUALITY_DEFAULT)));
            if(mode&32) CHECK(!tbvh_optimize(tree,1));
            if(mode&8) {
                s.flags&=~TBVH_BUILD_PRESPLIT;
                CHECK(!tbvh_set_build_settings(tree,&s));
            }
            inspect(tree);
            char path[64];
            for(auto source:{"cpp","rust"}){
                std::snprintf(path,sizeof(path),"%s-%d-%d",source,int(layout),mode);
                if(*source=='c') CHECK(!tbvh_save(tree,path));
                CHECK(!(dbl?tbvh_loadd(tree,path,nullptr):tbvh_load(tree,path,nullptr)));
                inspect(tree);
            }
            tbvh_destroy(tree);
        }
    }
}
