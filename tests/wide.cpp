#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <vector>
#include <cstdio>
using namespace tinybvh;
template<class T> void emit(T v){ if(fwrite(&v,sizeof(v),1,stdout)!=1) std::abort(); }
template<int M,class F,class I,class B,class V>
void compare(){
    for(bool weighted:{false,true}) for(I n:{1,3,4,37,32768}){
        std::vector<V> vertices(n*3);
        uint32_t seed=47;
        auto rnd=[&](){seed=1664525*seed+1013904223;return F(seed>>16)/65536;};
        for(I i=0;i<n;i++){
            const F x=rnd(),y=rnd(),z=rnd();
            for(int k=0;k<3;k++){
                V& v=vertices[i*3+k];v.x=x+rnd()/4;v.y=y+rnd()/4;v.z=z+rnd()/4;
            }
        }
        if(n==4)for(I i=0;i<12;i++){
            vertices[i].x=F(i%3==1);vertices[i].y=F(i%3==2);vertices[i].z=0;
        }
        B b;b.settings.enableThreading=false;b.settings.useSIMDifavailable=false;
        auto configure=[weighted](auto& tree){
            if(weighted){tree.c_trav=2.35f;tree.c_int=.7f;}
        };
        configure(b);
        std::vector<I> idx(n*3);
        for(I i=0;i<3*n;i++)idx[i]=3*n-1-i;
        if(n==37)b.Build(vertices.data(),idx.data(),n);
        else b.Build(vertices.data(),n);
        using Cpu=std::conditional_t<M==4,impl::BVH4_CPU<F,I>,impl::BVH8_CPU<F,I>>;
        BVHContext ctx;
        ctx.malloc=[](size_t bytes,void*){return memset(malloc64(bytes),0,bytes);};
        Cpu cpu(ctx);
        configure(cpu);
        cpu.settings.enableThreading=false;
        cpu.settings.useSIMDifavailable=false;
        if(n==37)cpu.Build(vertices.data(),idx.data(),n);
        else cpu.Build(vertices.data(),n);
        if(n<=37){
            struct Record { V point; F pad[4]; };
            std::vector<Record> records;
            for(const V& point:vertices)records.push_back({point,{F(-20),F(17),F(2),F(9)}});
            typename B::Slice view(&records[0].point,n*3,sizeof(Record));
            for(int k=0;k<14;k++){
                Cpu alt(ctx);
                configure(alt);
                alt.lQuads=k<6;
                alt.settings.enableThreading=false;
                alt.settings.useSIMDifavailable=false;
                switch(k<6 ? k : k-6){
                    case 0:alt.Build(view);break;
                    case 1:alt.Build(view,idx.data(),n);break;
                    case 2:alt.BuildHQ(view);break;
                    case 3:alt.BuildHQ(view,idx.data(),n);break;
                    case 4:alt.BuildHQ(vertices.data(),idx.data(),n);break;
                    case 5:alt.BuildHQ(vertices.data(),n);break;
                    case 6:alt.Build(vertices.data(),idx.data(),n);break;
                    default:alt.Build(vertices.data(),n);
                }
                emit(alt.usedBlocks);
                if constexpr(M==4)fwrite(alt.bvh4Data,64,alt.usedBlocks,stdout);
                else fwrite(alt.bvh8Data,64,alt.usedBlocks,stdout);
            }
        }
#if defined(BVH_USENEON) || defined(BVH_USEAVX2)
        if constexpr(sizeof(F)==4) if(weighted && n==32768) {
            for(int variant=0;variant<4;variant++){
                Cpu native(ctx);
                configure(native);
                native.settings.enableThreading=false;
                native.settings.binnedBVH=(variant&1)!=0;
                native.settings.useSpatialSplits=variant>=2;
                native.Build(vertices.data(),n);
                emit(native.SAHCost(0));
                emit(native.usedBlocks);
                if constexpr(M==4)fwrite(native.bvh4Data,64,native.usedBlocks,stdout);
                else fwrite(native.bvh8Data,64,native.usedBlocks,stdout);
            }
        }
#endif
        emit(cpu.SAHCost(0));
        emit(cpu.usedBlocks);
        if constexpr(M==4)fwrite(cpu.bvh4Data,64,cpu.usedBlocks,stdout);
        else fwrite(cpu.bvh8Data,64,cpu.usedBlocks,stdout);
        for(int j=0;j<1024;j++){
            using Vec=typename Cpu::Vec3;
            F x=rnd(),y=rnd(),z=rnd(),dx=rnd(),dy=rnd(),dz=rnd();
            typename Cpu::Ray ray(Vec(x,y,z),Vec(dx-F(.5),dy-F(.5),dz-F(.5)));
            if(n==4)ray=typename Cpu::Ray(Vec(x,y,1),Vec(F(-0.),0,-1),j%3?F(2):F(1));
            emit(uint8_t(cpu.IsOccluded(ray)));
            emit(cpu.Intersect(ray));
            emit(ray.hit.t);
            if(ray.hit.t<1000){emit(ray.hit.u);emit(ray.hit.v);emit(ray.hit.prim);}
        }
        for(I limit:{0,2,3,4}){
            tinybvh::impl::MBVH<M,F,I> w;
            configure(w);
            w.settings.enableThreading=false;
            w.settings.useSIMDifavailable=false;
            if(weighted && limit==2){w.c_trav=.375f;w.c_int=1.25f;}
            std::vector<F> probabilities(b.usedNodes);
            if(limit==2){
                for(I i=0;i<b.usedNodes;i++)probabilities[i]=F(1+(i%16))/16;
                w.nodeProb=probabilities.data();
            }
            if(limit==3){b.SplitLeafs(4);w.lQuads=true;}
            w.leafPrimLimit=limit==3?4:limit;
            if(weighted && limit==0){
                if(n==37)w.Build(vertices.data(),idx.data(),n);
                else w.Build(vertices.data(),n);
            }else w.ConvertFrom(b);
            if(limit==4){
                for(auto& v:vertices)v.y=v.x-v.y*2;
                w.Refit();
            }
            std::vector<uint32_t> blocks(w.usedNodes),base(w.usedNodes);
            std::vector<I> order(w.usedNodes);
            I count=w.BlockLayout(M/2,3,blocks.data(),base.data(),order.data());
            if (n >= 32768) {
                std::vector<uint32_t> spans(w.usedNodes),starts(w.usedNodes);
                std::vector<I> visits(w.usedNodes);
                w.settings.enableThreading=true;
                for (unsigned tasks : {2u, 7u}) {
                    I total=w.BlockLayoutParallel(tasks,M/2,3,spans.data(),starts.data(),visits.data());
                    if (total!=count) std::abort();
                    for(I k=0;k<count;k++){
                        const auto id=order[k];
                        if(visits[k]!=id || spans[id]!=blocks[id] || starts[id]!=base[id]) std::abort();
                    }
                }
                w.settings.enableThreading=false;
            }
            emit(count);
            for(I i=0;i<count;i++){auto id=order[i];emit(id);emit(blocks[id]);emit(base[id]);}
            emit(w.usedNodes);emit(w.LeafCount());emit(w.SAHCost());
            emit(w.LeafCount(1));emit(w.SAHCost(1));
            for(I i=0;i<w.usedNodes;i++){
                auto& a=w.mbvhNode[i];
                for(int k=0;k<3;k++)emit(a.aabbMin[k]);
                emit(a.firstTri);
                for(int k=0;k<3;k++)emit(a.aabbMax[k]);
                emit(a.triCount);
                for(auto j:a.child)emit(j);
                emit(a.childCount);
            }
        }
    }
}
int main(){
    compare<4,float,uint32_t,BVH,bvhvec4>();
    compare<8,float,uint32_t,BVH,bvhvec4>();
    compare<4,double,uint64_t,BVH_Double,bvhdbl3>();
    compare<8,double,uint64_t,BVH_Double,bvhdbl3>();
}
