// Isolate EmitNode writes using a prefilled, non-contiguous block layout.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>
using namespace tinybvh;

template<int M, class F, class I, class V> void run() {
    using Cpu = std::conditional_t<M == 4, impl::BVH4_CPU<F,I>, impl::BVH8_CPU<F,I>>;
    constexpr unsigned node = sizeof(typename Cpu::BVHNode) / 64;
    constexpr unsigned leaf = sizeof(impl::BVHTri4Leaf<F,I>) / 64;
    // One controlled leaf. Keeping identical extreme X bounds makes the
    // midpoint permutation independent of the other vertex components.
    {
        constexpr I n = 17;
        const F hi = std::numeric_limits<F>::max() / 4;
        const F lo = std::numeric_limits<F>::min();
        auto vertex = [](F x, F y, F z) {
            if constexpr(sizeof(F)==4) return V(x,y,z,0);
            else return V(x,y,z);
        };
        std::vector<V> verts(3*n);
        for (I i=0; i<n; ++i) {
            F z = i%2 ? -F(0) : F(0);
            verts[3*i] = vertex(-hi, z, lo);
            verts[3*i+1] = vertex(hi, -z, -lo);
            verts[3*i+2] = vertex(F(i), z, F(i+1));
        }
        impl::MBVH<M,F,I> wide;
        wide.bvh.settings.enableThreading = false;
        wide.bvh.BuildQuick(verts.data(), n);
        typename impl::MBVH<M,F,I>::MBVHNode nodes[2]{};
        wide.mbvhNode = nodes;
        nodes[0].child[0] = 1;
        nodes[0].childCount = 1;
        const uint32_t base[] = {2,0};
        constexpr uint32_t nullLeaf = 2 + node + leaf;
        constexpr size_t bytes = 64 * (nullLeaf + leaf + 2);
        Cpu cpu;
        auto* out = static_cast<typename Cpu::CacheLine*>(malloc64(bytes));
        if (!out) std::abort();
        if constexpr(M==4) cpu.bvh4Data = out;
        else cpu.bvh8Data = out;
        for (I size=1; size<=4; ++size) for (I first=0; first+size<=n; ++first) {
            nodes[1].firstTri = first;
            nodes[1].triCount = size;
            std::memset(out,0xa5,bytes);
            if constexpr(M==4) cpu.EmitNode(wide,base,0);
            else cpu.EmitNode(wide,base,nullLeaf,0);
            if (std::fwrite(out,1,bytes,stdout)!=bytes) std::abort();
        }
        wide.mbvhNode = nullptr;
    }
    for (I n : {1, 13, 37, 513}) {
        std::vector<V> verts(3*n);
        std::vector<I> faces(3*n);
        for (I i=0; i<n; i++) for (I k=0; k<3; k++) {
            auto& v = verts[3*i+k];
            v.x = F(n==13 ? 0 : i%19) + F(k==1)/2;
            v.y = F(n==13 ? 0 : i/19) + F(k==2)/2;
            v.z = (i+k)%2 ? -F(0) : F(0);
            if constexpr(sizeof(F)==4) v.w = 0;
            faces[3*i+k] = 3*n-1-(3*i+k);
        }
        impl::MBVH<M,F,I> wide;
        wide.bvh.settings.enableThreading = wide.settings.enableThreading = false;
        wide.bvh.settings.useSIMDifavailable = false;
        if (n==37) wide.bvh.Build(verts.data(),faces.data(),n);
        else wide.bvh.Build(verts.data(),n);
        wide.lQuads = true;
        wide.ConvertForCPULayout();
        std::vector<I> order(wide.usedNodes);
        std::vector<uint32_t> base(wide.usedNodes), blocks(wide.usedNodes);
        I count = wide.BlockLayout(node,leaf,blocks.data(),base.data(),order.data());
        for (I i=0; i<count; i++) base[order[i]] += 3+2*i;
        const uint32_t nullLeaf = blocks[0]+2*count+6;
        const size_t bytes = 64*(nullLeaf+leaf+3);
        // The CPU object's destructor uses the default aligned deallocator.
        Cpu cpu;
        auto* out = static_cast<typename Cpu::CacheLine*>(malloc64(bytes));
        if (!out) std::abort();
        if constexpr(M==4) cpu.bvh4Data = out;
        else cpu.bvh8Data = out;
        auto write = [&](I id) {
            if constexpr(M==4) cpu.EmitNode(wide,base.data(),id);
            else cpu.EmitNode(wide,base.data(),nullLeaf,id);
        };
        auto snapshot = [&] {
            if (std::fwrite(out,1,bytes,stdout)!=bytes) std::abort();
        };
        std::memset(out,0xa5,bytes);
        for (I id=0; id<wide.usedNodes; id++) if (wide.mbvhNode[id].isLeaf()) write(id);
        snapshot();
        write(0);
        snapshot();
        for (I i=count; i>0; --i) write(order[i-1]);
        snapshot();
        // EmitNode compacts the occupied child slots but uses original lane
        // numbers for BVH4's permutation. Do not reuse this as a query tree.
        auto& root = wide.mbvhNode[0];
        if (!root.child[M-1]) root.child[M-1] = root.child[0];
        else --root.childCount;
        root.child[0] = 0;
        std::memset(out,0xa5,bytes);
        write(0);
        snapshot();
    }
}
int main() {
    run<4,float,uint32_t,bvhvec4>(); run<8,float,uint32_t,bvhvec4>();
    run<4,double,uint64_t,bvhdbl3>(); run<8,double,uint64_t,bvhdbl3>();
}
