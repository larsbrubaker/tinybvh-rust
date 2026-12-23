// Member BVH::Load has two failure phases. Capture the destination after
// each call, including the valid empty state where no ray may be traced.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if (std::fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

template<class F, class I, class V> void check() {
    using B = impl::BVH<F,I>;
    using P = typename B::Vec3;
    using Slice = typename B::Slice;
    constexpr I n = 37;
    std::vector<V> v;
    std::vector<I> faces;
    for (I i=0; i<n; ++i) {
        for (auto p : {P(i*2,0,0),P(i*2+1,0,0),P(i*2,1,0)}) v.emplace_back(p);
        for (I k=0;k<3;k++) faces.push_back(3*i+k);
    }
    B dst, soup, indexed, presplit;
    impl::BVH4_CPU<F,I> other;
    soup.c_trav=0.75f; soup.c_int=2.5f;
    indexed.c_trav=1.25f; indexed.c_int=1.75f;
    dst.Build(v.data(), I(17));
    soup.Build(v.data(),n);
    indexed.Build(v.data(),faces.data(),n);
    other.Build(v.data(),n);
    presplit.settings.usePresplitting=true;
    presplit.settings.presplitFactor=1.5f;
    presplit.settings.enableThreading=false;
    auto wider=v;
    for(I i=0;i<n;++i) wider[3*i+1].x+=F(.5);
    presplit.Build(wider.data(),n);
    impl::BLASInstance<F,I> instances[2];
    instances[0].blasIdx=instances[1].blasIdx=0;
    instances[1].transform[3]=F(80);
    impl::BVHBase<F,I>* list[]={&soup};
    B tlas;
    tlas.Build(instances,2,list,1);
    if(!tlas.Save("tlas",false)) std::abort();
    if (presplit.triCount<=n || !presplit.Save("presplit",true)) std::abort();
    if (!dst.Save("old",true) || !soup.Save("soup",true) || !soup.Save("external",false)
        || !indexed.Save("indexed",true) || !other.Save("packed")) std::abort();
    uint32_t maps[2*n] = {};
    for (I i=1;i<n;i+=2) maps[i]=~0u;
    dst.SetOpacityMicroMaps(maps,4);
    auto snapshot = [&](bool ok, B& tree) {
        emit(uint8_t(ok)); emit(uint8_t(tree.hasOpacityMicroMaps()));
        emit(uint8_t(tree.isRefittable())); emit(uint8_t(tree.isRebuildable()));
        emit(uint8_t(tree.mayHaveHoles())); emit(uint8_t(tree.hasOrderedNodes()));
        emit(uint8_t(tree.isOverAABBs())); emit(uint8_t(tree.isOverIndices()));
        emit(tree.c_trav); emit(tree.c_int);
        emit(tree.usedNodes); emit(tree.idxCount);
        if (!tree.usedNodes) return;
        for (I i=0; i<tree.usedNodes; ++i) if (i!=1) {
            auto& a = tree.bvhNode[i];
            for (int k=0;k<3;k++) emit(a.aabbMin[k]);
            for (int k=0;k<3;k++) emit(a.aabbMax[k]);
            emit(a.leftFirst); emit(a.triCount);
        }
        for (I i=0;i<tree.idxCount;i++) emit(tree.primIdx[i]);
        for (I i=0;i<=n;i++) {
            impl::Ray<F,I> r(P(i*2+F(.125),F(.25),3),P(0,0,-1),F(7));
            emit(uint8_t(tree.IsOccluded(r))); emit(tree.Intersect(r));
            emit(r.hit.t); emit(r.hit.u); emit(r.hit.v); emit(r.hit.prim); emit(r.hit.inst);
        }
    };
    auto record = [&](bool ok) { snapshot(ok, dst); };
    auto swapped=v;
    for (I i=0; i<n; ++i) {
        std::swap(swapped[i*3+1],swapped[i*3+2]);
        std::swap(faces[i*3+1],faces[i*3+2]);
    }
    struct Pair { V point, padding; };
    std::vector<Pair> pairs;
    for (auto& p:v) pairs.push_back({p,p});
    pairs.push_back({V(P(99,98,97)),v[0]});
    Slice extra(&pairs[0].point,3*n+1,sizeof(Pair));
    Slice strided(&pairs[0].point,3*n,sizeof(Pair));
    Slice none(nullptr,0,0);
    record(dst.Load("soup",v.data(),n-1));
    record(dst.Load("indexed",v.data(),faces.data(),n-1));
    record(dst.Load("packed",none));
    record(dst.Load("soup",v.data(),faces.data(),n));
    record(dst.Load("soup",none));
    record(dst.Load("soup",swapped.data(),n));
    record(dst.Load("external",none));
    record(dst.Load("external",swapped.data(),n));
    record(dst.Load("indexed",v.data(),n));
    record(dst.Load("indexed",none));
    record(dst.Load("indexed",v.data(),faces.data(),n));
    record(dst.Load("soup",strided));
    record(dst.Load("indexed",strided,faces.data(),n));
    // The count in the file is the number of fragments. Even a matching
    // original triangle array fails the member loader's early check.
    record(dst.Load("presplit",wider.data(),n));
    record(dst.Load("presplit",none));
    // Correct external count isolates the TLAS check from missing vertices.
    record(dst.Load("tlas",v.data(),I(2)));
    record(dst.Load("soup",none));
    // In-place Load compares the supplied count to the file fragment
    // count. Only the original 37 triangles are actually referenced.
    auto padded=wider;
    if (presplit.triCount != 2*n) std::abort();
    padded.resize(3*presplit.triCount);
    record(dst.Load("presplit",padded.data(),presplit.triCount));
    if (!dst.Save("padded",true)) std::abort();
    record(dst.Load("padded",none));
    record(dst.Load("soup",extra));
    if (!dst.Save("trailing",true)) std::abort();
    // Observe both sides of the handoff. The borrowed alias must be
    // detached before destruction. The file-backed owner stays live.
    record(dst.Load("indexed",none));           // 20
    B alias;
    alias.ReferenceFrom(dst);
    snapshot(true,alias);                       // 21
    alias.DropReference();
    snapshot(true,alias);                       // 22
    record(true);                               // 23
    B held(static_cast<B&&>(dst));
    record(true);                               // 24
    dst.ReleaseOwnership();
    record(true);                               // 25
    record(dst.Load("soup",extra));             // 26
    dst.FreeGeometry();                         // caller-supplied data survives
    record(true);                               // 27
    snapshot(true,held);                        // 28
    dst=static_cast<B&&>(held);
    snapshot(true,held);                        // 29
    record(true);                               // 30
    record(dst.Load("soup",extra));             // 31

    // Only shorten the optional geometry trailer. The full object, node
    // array and primitive permutation are present in every file.
    auto prefix = [&](const char* file, const char* output, B& src, size_t trailer) {
        const size_t bytes = sizeof(uint32_t) + sizeof(I) + sizeof(B)
            + src.usedNodes * sizeof(*src.bvhNode) + src.idxCount * sizeof(I) + trailer;
        std::vector<char> data(bytes);
        FILE* in = std::fopen(file, "rb");
        if (!in || std::fread(data.data(), 1, bytes, in) != bytes) std::abort();
        std::fclose(in);
        FILE* out = std::fopen(output, "wb");
        if (!out || std::fwrite(data.data(), 1, bytes, out) != bytes) std::abort();
        std::fclose(out);
    };
    prefix("soup", "soup-bare", soup, 0);
    prefix("soup", "soup-part", soup, 8 + sizeof(V) + 1);
    prefix("indexed", "indexed-bare", indexed, 0);
    prefix("indexed", "indexed-part", indexed, 8 + v.size() * sizeof(V) + sizeof(I) + 1);
    record(dst.Load("soup-bare",swapped.data(),n));             // 32
    record(dst.Load("indexed-bare",v.data(),faces.data(),n-1)); // 33 early mismatch
    record(dst.Load("indexed-bare",v.data(),n));                // 34 late mismatch
    record(dst.Load("indexed-bare",v.data(),faces.data(),n));   // 35
    record(dst.Load("soup-bare",none));                         // 36 no embedded data
    record(dst.Load("soup-part",swapped.data(),n));             // 37
    record(dst.Load("indexed-part",strided,faces.data(),n));    // 38
    record(dst.Load("soup-part",strided));                      // 39
    record(dst.Load("indexed-bare",none));                      // 40
    record(dst.Load("indexed-part",v.data(),faces.data(),n));   // 41
    record(dst.Load("soup-part",v.data(),faces.data(),n));      // 42 late mismatch
    record(dst.Load("soup",extra));                             // 43 recover
}

int main(int, char** argv) {
    if (argv[1][0]=='4') check<float,uint32_t,bvhvec4>();
    else check<double,uint64_t,bvhdbl3>();
}
