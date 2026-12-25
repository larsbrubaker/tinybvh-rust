// Hardware-native C++ baseline. The scalar builder retains the same
// partition choices. Optionally test the upstream default SIMD builder.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <chrono>
#include <thread>
#include <vector>
#include <cstdio>
using namespace tinybvh;
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
template<class T> T read_word(){
    T x;
    if(std::fread(&x,sizeof(T),1,stdin)!=1) std::abort();
    return x;
}
template<class F,class V> V xyz(){
    F x=read_word<F>(),y=read_word<F>(),z=read_word<F>();
    return V(x,y,z);
}
template<class F,class V,class Vertex,class Tree,class RayType>
void run(unsigned threads,bool native){
    const unsigned n=read_word<unsigned>(), m=read_word<unsigned>();
    std::vector<Vertex> triangles(n*3);
    for(auto &p:triangles)p=xyz<F,V>();
    std::vector<RayType> rays(m);
    for(auto &r:rays){
        auto o=xyz<F,V>(),d=xyz<F,V>();
        r=RayType(o,d);
    }
    auto batch=[&](auto fn){
        std::vector<std::thread> workers;
        const unsigned chunk=(m+threads-1)/threads;
        auto work=[&](unsigned i){
            for(unsigned k=i;k<m && k<i+chunk;k++)fn(k);
        };
        for(unsigned i=chunk;i<m;i+=chunk)workers.emplace_back(work,i);
        work(0);
        for(auto &t:workers)t.join();
    };
#ifdef PACKED
    using I=std::conditional_t<sizeof(F)==4,uint32_t,uint64_t>;
    // Two words per triangle at resolution eight, plus one edge guard.
    std::vector<uint32_t> maps(2*n+1);
    for(uint32_t j=0;j<maps.size();++j)maps[j]=0x5a3c9741u^(j*0x9e3779b9u);
    for(int repeat=0;repeat<6;repeat++){
        auto queries=[&](auto& cpu){
            auto out=rays;
            auto start=Clock::now();
            std::vector<int> costs(m);
            batch([&](unsigned i){costs[i]=cpu.Intersect(out[i]);});
            double closest=ms(start);
            start=Clock::now();
            std::vector<unsigned char> shadow(m);
            batch([&](unsigned i){shadow[i]=cpu.IsOccluded(rays[i]);});
            double any=ms(start);
            std::fprintf(stderr," %f %f",closest,any);
            if(repeat==5)for(unsigned i=0;i<m;i++){
                const auto& h=out[i].hit;
                for(F x:{h.t,h.u,h.v})std::fwrite(&x,sizeof(F),1,stdout);
                std::fwrite(&h.prim,sizeof(I),1,stdout);
                std::fwrite(&shadow[i],1,1,stdout);
                std::fwrite(&costs[i],4,1,stdout);
            }
        };
        auto profile=[&](auto& cpu){
            cpu.settings.enableThreading=threads>1;
            constexpr bool hq=std::is_same_v<std::decay_t<decltype(cpu)>,Tree>;
            cpu.settings.useSIMDifavailable=hq; // packed layouts keep the binary tree fixed
            auto start=Clock::now();
            if constexpr (hq) cpu.BuildHQ(triangles.data(),n);
            else cpu.Build(triangles.data(),n);
            double build=ms(start);
            std::fprintf(stderr," %f",build);
            queries(cpu);
            using Layout=std::decay_t<decltype(cpu)>;
            if constexpr(std::is_same_v<Layout,impl::BVH4_CPU<F,I>> ||
                         std::is_same_v<Layout,impl::BVH8_CPU<F,I>>) {
                cpu.SetOpacityMicroMaps(maps.data(),8);
                queries(cpu);
                cpu.SetOpacityMicroMaps(nullptr,0);
            }
        };
        F costs[4];
        uint32_t counts[4];
        auto maintain=[&](auto& tree,unsigned i){
            auto original=triangles;
            for(auto& p:triangles)p.z+=F(.25);
            auto start=Clock::now();
            tree.Refit();
            double refit=ms(start);
            costs[i]=tree.SAHCost(0);
            counts[i]=tree.usedBlocks;
            start=Clock::now();
            tree.Optimize(4,8);
            double optimize=ms(start);
            costs[i+1]=tree.SAHCost(0);
            counts[i+1]=tree.usedBlocks;
            std::fprintf(stderr," %f %f",refit,optimize);
            std::copy(original.begin(),original.end(),triangles.begin());
        };
        impl::BVH4_CPU<F,I> four;
        impl::BVH8_CPU<F,I> eight;
        std::fprintf(stderr,"TIMING");
        profile(four);
        maintain(four,0);
        profile(eight);
        maintain(eight,2);
        if constexpr (sizeof(F)==4) {
            BVH_DOBB oriented;
            profile(oriented);
#if defined(BVH_USENEON) || defined(BVH_USEAVX)
            if (native) {
                Tree bonsai;
                profile(bonsai);
            }
#endif
        }
        if(repeat==5)for(unsigned i=0;i<4;i++){
            std::fwrite(&costs[i],sizeof(F),1,stdout);
            std::fwrite(&counts[i],4,1,stdout);
        }
        std::fprintf(stderr,"\n");
    }
#else
    for(int repeat=0;repeat<6;repeat++){
        Tree tree;
        tree.settings.enableThreading=threads>1;
        tree.settings.useSIMDifavailable=native;
        auto start=Clock::now();
        tree.Build(triangles.data(),n);
        double build=ms(start);
        auto out=rays;
        start=Clock::now();
        std::vector<int> costs(m);
        batch([&](unsigned i){costs[i]=tree.Intersect(out[i]);});
        double closest=ms(start);
        start=Clock::now();
        std::vector<unsigned char> shadow(m);
        batch([&](unsigned i){shadow[i]=tree.IsOccluded(rays[i]);});
        double any=ms(start);
        using I=std::conditional_t<sizeof(F)==4,uint32_t,uint64_t>;
        tinybvh::impl::MBVH<4,F,I> wide4;
        tinybvh::impl::MBVH<8,F,I> wide8;
        wide4.settings.enableThreading=wide8.settings.enableThreading=threads>1;
        start=Clock::now();
        wide4.ConvertFrom(tree);
        double four=ms(start);
        start=Clock::now();
        wide8.ConvertFrom(tree);
        double eight=ms(start);
        Tree quick;
        quick.settings.enableThreading=false;
        quick.BuildQuick(triangles.data(),n);
        quick.settings.enableThreading=threads>1;
        start=Clock::now();
        quick.Optimize(4,8,F(0.1));
        double optimize=ms(start);
        Tree spatial;
        spatial.settings.enableThreading=threads>1;
        spatial.settings.useSIMDifavailable=false;
        start=Clock::now();
        spatial.BuildHQ(triangles.data(),n);
        double hq=ms(start);
        Tree animated;
        animated.settings.enableThreading=false;
        auto moved=triangles;
        animated.BuildQuick(moved.data(),n);
        tinybvh::impl::BVH_Verbose<F,I> verbose;
        verbose.ConvertFrom(animated);
        // Use the same fixed midpoint tree as the BVH2 refit. Conversion
        // copies the vertex pointer, so the move below reaches both widths.
        impl::MBVH<4,F,I> animated4;
        impl::MBVH<8,F,I> animated8;
        animated4.settings.enableThreading=animated8.settings.enableThreading=false;
        animated4.ConvertFrom(animated);
        animated8.ConvertFrom(animated);
        for(auto& v:moved)v.z+=F(0.25);
        start=Clock::now();
        animated.Refit();
        double refit=ms(start);
        start=Clock::now();
        verbose.Refit();
        double verboseRefit=ms(start);
        start=Clock::now();
        animated4.Refit();
        double refit4=ms(start);
        start=Clock::now();
        animated8.Refit();
        double refit8=ms(start);
        Tree fitted;
        fitted.settings.enableThreading=false;
        fitted.BuildQuick(triangles.data(),n);
        fitted.settings.enableThreading=threads>1;
        start=Clock::now();
        fitted.FitLeafs(4);
        double fit=ms(start);
        start=Clock::now();
        fitted.Compact();
        double compact=ms(start);
        Tree sweep;
        sweep.settings.enableThreading=threads>1;
        sweep.settings.useSIMDifavailable=false;
        sweep.settings.useFullSweep=true;
        start=Clock::now();
        sweep.Build(triangles.data(),n);
        double sweepTime=ms(start);
        Tree hp, presplit;
        hp.settings.enableThreading=threads>1;
        hp.settings.useSIMDifavailable=false;
        hp.settings.useHPLOC=true;
        start=Clock::now();
        hp.Build(triangles.data(),n);
        double hpTime=ms(start);
        presplit.settings.enableThreading=threads>1;
        presplit.settings.useSIMDifavailable=false;
        presplit.settings.usePresplitting=true;
        presplit.settings.presplitFactor=0.3f;
        presplit.settings.presplitPostPass=true;
        start=Clock::now();
        presplit.Build(triangles.data(),n);
        double presplitTime=ms(start);
        Tree binned;
        binned.settings.enableThreading=threads>1;
        binned.settings.useSIMDifavailable=native;
        binned.settings.binnedBVH=true;
        start=Clock::now();
        binned.Build(triangles.data(),n);
        double binnedTime=ms(start);
        // Canonicalize schedule-dependent node addresses outside the timer.
        if(repeat==5){
            sweep.settings.enableThreading=false;
            sweep.Compact();
            presplit.settings.enableThreading=false;
            presplit.Compact();
            binned.settings.enableThreading=false;
            binned.Compact();
        }
        std::fprintf(stderr,"TIMING %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f\n",build,closest,any,four,eight,optimize,hq,refit,fit,compact,verboseRefit,refit4,refit8,sweepTime,hpTime,presplitTime,binnedTime);
        if(repeat==5)for(unsigned i=0;i<m;i++){
            auto& h=out[i].hit;
            for(F x:{h.t,h.u,h.v})std::fwrite(&x,sizeof(F),1,stdout);
            std::fwrite(&h.prim,sizeof(h.prim),1,stdout);
            std::fwrite(&shadow[i],1,1,stdout);
            std::fwrite(&costs[i],4,1,stdout);
        }
        if(repeat==5)for(auto* bvh:{&quick,&spatial,&animated,&fitted,&sweep,&hp,&presplit,&binned}){
            for(I i=0;i<bvh->usedNodes;i++)if(i!=1){
                const auto& node=bvh->bvhNode[i];
                std::fwrite(&node.aabbMin,sizeof(F),3,stdout);
                std::fwrite(&node.leftFirst,sizeof(I),1,stdout);
                std::fwrite(&node.aabbMax,sizeof(F),3,stdout);
                std::fwrite(&node.triCount,sizeof(I),1,stdout);
            }
            std::fwrite(bvh->primIdx,sizeof(I),bvh->idxCount,stdout);
        }
        if(repeat==5)for(I i=0;i<verbose.usedNodes;i++)if(i!=1){
            const auto& node=verbose.bvhNode[i];
            std::fwrite(&node.aabbMin,sizeof(F),3,stdout);
            std::fwrite(&node.aabbMax,sizeof(F),3,stdout);
        }
        if(repeat==5){
            auto recordWide=[](const auto& wide){
                const uint64_t count=wide.usedNodes;
                std::fwrite(&count,sizeof(count),1,stdout);
                for(I i=0;i<wide.usedNodes;i++){
                    const auto& node=wide.mbvhNode[i];
                    std::fwrite(&node.aabbMin,sizeof(F),3,stdout);
                    std::fwrite(&node.aabbMax,sizeof(F),3,stdout);
                    std::fwrite(&node.triCount,sizeof(I),1,stdout);
                    if(node.triCount)std::fwrite(&node.firstTri,sizeof(I),1,stdout);
                    std::fwrite(&node.childCount,sizeof(node.childCount),1,stdout);
                    std::fwrite(node.child,sizeof(I),node.childCount,stdout);
                }
            };
            recordWide(animated4);
            recordWide(animated8);
            recordWide(wide4);
            recordWide(wide8);
            const uint64_t count=tree.idxCount;
            std::fwrite(&count,sizeof(count),1,stdout);
            std::fwrite(tree.primIdx,sizeof(I),tree.idxCount,stdout);
        }
    }
#endif
}
int main(int, char** args){
    unsigned workers=std::atoi(args[2]);
    bool native=std::atoi(args[3])!=0;
    if(args[1][0]=='4')run<float,bvhvec3,bvhvec4,BVH,Ray>(workers,native);
    else run<double,bvhdbl3,bvhdbl3,BVH_Double,RayEx>(workers,native);
}
