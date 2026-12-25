// Reuse the upstream scene factories and transform generators. Send the
// inputs as well as results since argument evaluation order varies by compiler.
#include <cmath>
#define main upstream_simd_main
#include "tests/tiny_bvh_simd_reference_test.cpp"
#undef main

template<typename T> void emit(T x) {
    if (fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}
template<class RayT, class Tree> void trace(const Tree& tree, int count) {
    uint32_t seed = 0x9E3779B9u;
    for (int i = 0; i < RAYS; ++i) {
        const float span = SCENE_SIZE * 1.4f, margin = SCENE_SIZE * 0.2f;
        bvhvec3 o(tinybvh_rndfloat(seed) * span - margin, tinybvh_rndfloat(seed) * span - margin,
                  tinybvh_rndfloat(seed) * span - margin);
        o.z += (i % count) * INST_SPACING;
        bvhvec3 d = tinybvh_rndvec3(seed);
        if ((i & 7) == 0) d[i % 3] = 0, d = tinybvh_normalize(d);
        for (float x : {o.x, o.y, o.z, d.x, d.y, d.z}) emit(x);
        RayT ray(o, d);
        emit(uint32_t(tree.Intersect(ray)));
        emit(ray.hit.t);
        if (ray.hit.t < BVH_FAR) {
            emit(ray.hit.u);
            emit(ray.hit.v);
            emit(uint64_t(ray.hit.prim));
            emit(uint64_t(ray.hit.inst));
            emit(uint8_t(tree.IsOccluded(RayT(o, d, ray.hit.t * 0.99f))));
        }
        emit(uint8_t(tree.IsOccluded(RayT(o, d))));
    }
}

#if defined(BVH_USEAVX2) || defined(BVH_USENEON)
static void builder(const Scene& scene, bool force, bool strided, int mode, bool threaded = false) {
    BVH tree;
    tree.settings.enableThreading = threaded;
    tree.settings.keepSplitting = force;
    tree.settings.binnedBVH = mode == 0 || mode == 6 || mode == 7;
    if (mode >= 1 && mode <= 4) tree.settings.bonsaiTopTree = mode - 1;
    if (mode == 5) {
        tree.settings.bonsaiGridPrims = 64;
        tree.settings.bonsaiPruneFactor = 0;
    }
    tree.settings.usePresplitting = mode >= 6 && mode < 10;
    if (mode >= 10 && mode < 14) {
        tree.settings.useSpatialSplits = true;
        tree.settings.bonsaiTopTree = mode - 10;
        if (mode == 13) tree.settings.bonsaiPruneFactor = 0;
    }
    if (mode >= 14) {
        if(mode >= 18) { tree.c_trav = 1.7f; tree.c_int = 0.85f; }
        tree.settings.useSpatialSplits = (mode >= 15 && mode <= 17) || mode == 20;
        tree.settings.binnedBVH = mode == 16 || mode == 18;
        tree.settings.spatialSkipSmallestAxis = false;
        tree.settings.minSpatialOverlap = 0.f;
        tree.settings.postOptimize = mode == 17;
        tree.settings.optimizeIterations = 3;
    }
    tree.settings.presplitPostPass = mode % 2 == 1;
    if (mode == 8) tree.settings.presplitFactor = 1.75f;
    struct Record { bvhvec4 point, padding; };
    std::vector<Record> records;
    const auto* ids = scene.indices.empty() ? nullptr : scene.indices.data();
    if (strided) {
        for (auto v : scene.verts) records.push_back({v, bvhvec4(1000)});
        BVH::Slice slice(&records[0].point, uint32_t(records.size()), sizeof(Record));
        if (mode >= 14) tree.Build(slice, ids, ids ? scene.triCount : 0);
        else if (ids) tree.BuildSIMD(slice, ids, scene.triCount);
        else tree.BuildSIMD(slice);
    } else if (mode >= 14) {
        if (ids) tree.Build(scene.verts.data(), ids, scene.triCount);
        else tree.Build(scene.verts.data(), scene.triCount);
    } else if (ids) tree.BuildSIMD(scene.verts.data(), ids, scene.triCount);
    else tree.BuildSIMD(scene.verts.data(), scene.triCount);
    if (threaded) {
        // Record the original permutation before removing allocation order.
        emit(uint32_t(tree.usedNodes));
        emit(uint32_t(tree.idxCount));
        for (uint32_t i=0;i<tree.idxCount;++i) emit(tree.primIdx[i]);
        tree.settings.enableThreading = false;
        tree.Compact();
    }
    emit(uint32_t(tree.usedNodes));
    for (uint32_t i=0; i<tree.usedNodes; ++i) if (i!=1) {
        const auto& n = tree.bvhNode[i];
        for (int k=0;k<3;++k) emit(n.aabbMin[k]);
        emit(n.leftFirst);
        for (int k=0;k<3;++k) emit(n.aabbMax[k]);
        emit(n.triCount);
    }
    emit(uint32_t(tree.idxCount));
    for (uint32_t i=0;i<tree.idxCount;++i) emit(tree.primIdx[i]);
}

static void builders(const Scene& scene) {
    for (int mode=0; mode<21; ++mode)
        for (bool force : {false,true})
            for (bool strided : {false,true}) builder(scene,force,strided,mode);
}
#endif

#ifdef BVH_USEAVX2
// Eight-ray packets. Vary octants within and across packets, the working
// ray limits, and the initial hit fields which must survive on misses.
template<class Tree> void bundles(const Tree& tree, int count, bool masked=false) {
    uint32_t seed = 0x41564732u;
    for (int batch = 0; batch < 128; ++batch) {
        Ray rays[64];
        bool shadow[64];
        for (int i = 0; i < 64; ++i) {
            bvhvec3 o, d;
            int octant = batch % 4 == 0 ? i / 8 : batch % 4 == 1 ? i % 8 : (batch / 4) % 8;
            for (int axis = 0; axis < 3; ++axis) {
                o[axis] = tinybvh_rndfloat(seed) * 10;
                d[axis] = (tinybvh_rndfloat(seed) + 0.01f) * ((octant & (1 << axis)) ? 1 : -1);
            }
            if (batch % 4 == 3) d.x = 0, d.y = -0.0f;
            o.z += (batch % count) * INST_SPACING;
            const float limit = (i % 3) ? BVH_FAR : tinybvh_rndfloat(seed) * 4;
            rays[i] = Ray(o,d,limit);
            if(masked)rays[i].mask=i?0xffffu:uint32_t(batch%16)<<28;
            rays[i].hit.prim = 1234567;
            rays[i].hit.inst = 17;
            rays[i].hit.u = 0.25f;
            rays[i].hit.v = 0.75f;
            for (float x : {o.x,o.y,o.z,d.x,d.y,d.z,limit}) emit(x);
        }
        emit(tree.IsOccludedBundle(rays, shadow));
        emit(tree.IntersectBundle(rays));
        for (int i = 0; i < 64; ++i) {
            const auto& h = rays[i].hit;
            emit(uint8_t(shadow[i]));
            emit(h.t); emit(h.u); emit(h.v); emit(h.prim); emit(h.inst);
        }
    }
}
#endif

template<class Acc> void compare(const Scene& scene, bool instances) {
    using Base = typename Acc::Base;
    using R = typename Base::Ray;
    Acc tree;
    tree.settings.enableThreading = false;
    Build(tree, scene);
    trace<R>(tree, 1);
    if (!instances) return;
    using Inst = typename Base::BLASInstance;
    Inst group[INSTANCES];
    for (int i = 0; i < INSTANCES; ++i) {
        group[i] = Inst(0);
        SetTransform(group[i], i);
        for (int j = 0; j < 16; ++j) emit(float(group[i].transform[j]));
    }
    Base* blas = &tree;
    typename Base::BVH tlas;
    tlas.Build(group, INSTANCES, &blas, 1);
    trace<R>(tlas, INSTANCES);
}
#include "support/simd_opacity.h"
int main() {
    compare_opacity();
#ifdef BVH_USEAVX2
    // The numerator test passes for this subnormal triangle, even though
    // the reciprocal of its determinant overflows in single precision.
    {
        for(float w : {1.f,0x1p-65f}) {
            const float h=0x1p-130f/w;
            bvhvec4 tri[3]={bvhvec4(0,0,0,0),bvhvec4(w,0,0,0),bvhvec4(0,h,0,0)};
            BVH8_CPU tree;
            tree.settings.enableThreading=false;
            tree.settings.useSIMDifavailable=false;
            tree.Build(tri,1);
            for(float limit:{1.f,2.f}) {
                Ray r(bvhvec3(w*.25f,h*.25f,1),bvhvec3(0,0,-1),limit);
                emit(uint32_t(tree.IsOccluded(r)));
                emit(tree.Intersect(r));
                emit(r.hit.t);emit(r.hit.u);emit(r.hit.v);emit(r.hit.prim);
            }
        }
    }
#endif
    for (int i = 0; i < 3; ++i) {
        Scene s = i == 1 ? MakeGrid(48, 777) : MakeSoup(4000, 12345);
        if (i == 2) AddOpacityMaps(s, 4, 4321);
        emit(uint32_t(s.verts.size()));
        for (auto v : s.verts) for (float x : {v.x, v.y, v.z}) emit(x);
        emit(uint32_t(s.indices.size()));
        for (auto v : s.indices) emit(v);
        emit(uint32_t(s.opmap.size()));
        for (auto v : s.opmap) emit(v);
        compare<BVH4_CPU>(s, i == 0);
        compare<BVH8_CPU>(s, i == 0);
        compare<BVH4_Double>(s, i == 0);
#ifdef BVH_USEAVX2
        BVH4_CPU four;
        four.settings.enableThreading = false;
        Build(four,s);
        bundles(four,1);
        BLASInstance group[INSTANCES];
        for (int j = 0; j < INSTANCES; ++j) {
            group[j] = BLASInstance(0);
            SetTransform(group[j],j);
            for (int k=0; k<16; ++k) emit(group[j].transform[k]);
        }
        BVHBase* blas = &four;
        BVH top;
        top.Build(group,INSTANCES,&blas,1);
        bundles(top, INSTANCES);
        for(int j=0;j<INSTANCES;j++)group[j].mask=1u<<(28+j);
        BVH weighted;
        weighted.c_trav=2.75f;
        weighted.c_int=0.625f;
        weighted.Build(group,INSTANCES,&blas,1);
        bundles(weighted,INSTANCES,true);
#endif
#if defined(BVH_USEAVX2) || defined(BVH_USENEON)
        if (i == 2) {
            // Symmetric SAH choices, coincident leaves, signed-zero ties.
            s = Scene{};
            for (int n=0; n<8192; ++n) {
                const float x = float((n*2371) % 127);
                s.verts.emplace_back(x,0.f,-0.f,0.f);
                s.verts.emplace_back(x,1.f,0.f,0.f);
                s.verts.emplace_back(x,0.f,1.f,0.f);
                s.triCount++;
            }
            for (auto v : s.verts) for (float x : {v.x,v.y,v.z}) emit(x);
        }
        builders(s);
#endif
    }
#if defined(BVH_USEAVX2) || defined(BVH_USENEON)
    // Centers on either side of all seven bin boundaries. The extent is
    // exactly eight, with flat triangles normal to the selected axis.
    for (int axis=0; axis<3; ++axis) for (int plane=1; plane<8; ++plane)
    for (bool signedZero : {false,true}) {
        Scene edge;
        const float x = float(plane) / (2.f * 0.49999f);
        for (float center : {0.f, 8.f, std::nextafter(x, 0.f), x, std::nextafter(x, 8.f)}) {
            for (int v=0; v<3; ++v) {
                float p[3] = {};
                p[axis] = center;
                p[(axis+1)%3] = v==1 ? 1.f : 0.f;
                p[(axis+2)%3] = v==2 ? 1.f : signedZero ? -0.f : 0.f;
                edge.verts.emplace_back(p[0],p[1],p[2],0.f);
                for (float f : p) emit(f);
            }
            ++edge.triCount;
        }
        for (bool force : {false,true}) builder(edge,force,false,0);
    }
    // Exercise the 1024-fragment threshold on either side. Long,
    // skinny triangles cross several successive partition planes.
    Scene strips;
    for (int i=0; i<4097; ++i) {
        float x=float((i*2371)%128), y=float(i/128);
        float w=(i%11==0) ? 32.f : 0.75f;
        strips.verts.emplace_back(x,y,0.f,0.f);
        strips.verts.emplace_back(x+w,y+0.5f,0.f,0.f);
        strips.verts.emplace_back(x+w,y+0.51f,0.f,0.f);
        strips.triCount++;
        if (i==1023 || i==1024 || i==4096) builder(strips,false,false,10);
    }
    Scene bunny;
    auto* file = fopen("cpp-reference/testdata/bunny.bin","rb");
    if (!file || fread(&bunny.triCount,4,1,file)!=1) std::abort();
    bunny.verts.resize(bunny.triCount * 3);
    if (fread(bunny.verts.data(),16,bunny.verts.size(),file)!=bunny.verts.size()) std::abort();
    fclose(file);
    for (bool threaded : {false, true})
        for (int mode : {0,1,6,7,8,9,10,13,14,15,16,17,18,19,20})
            builder(bunny,false,false,mode,threaded);
#endif
}
