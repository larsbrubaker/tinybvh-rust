// A packed comb with three deferred siblings per level.
// Both ARM kernels visit lane zero first.
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>
using namespace tinybvh;

template<class T> void emit(T x) {
    if (std::fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

template<class F, class I, class V> void run(const char* path) {
    using Tree = impl::BVH4_CPU<F,I>;
    using Node = typename Tree::BVHNode;
    using Leaf = typename Tree::BVHTri4Leaf;
    constexpr unsigned levels = 85, count = levels * 3 + 1;
    static_assert(count - 1 < TINYBVH_STACK_SIZE * 2);
    struct alignas(64) Data { Node nodes[levels]; Leaf leaves[count]; } data{};
    static_assert(sizeof(Data) == levels*sizeof(Node) + count*sizeof(Leaf));

    for (unsigned i=0; i<levels; ++i) {
        auto& n = data.nodes[i];
        for (unsigned j=0; j<4; ++j) {
            n.xmin[j] = n.ymin[j] = -1;
            n.xmax[j] = count + 2;
            // Row three misses all four children of the final node.
            // The first deferred leaf is then number four, with 252 pending.
            n.ymax[j] = i+1 == levels ? 11 : 14;
            n.zmin[j] = n.zmax[j] = 0;
            n.perm[j] = (3-j)*0x5555u;
            if (j == 0 && i+1 < levels) n.child[j] = (i+1)*sizeof(Node)/64;
            else {
                // Leaf number equals the number of deferred entries popped.
                unsigned k = (levels-1-i)*3+j;
                n.child[j] = Tree::LEAF_BIT | ((levels*sizeof(Node)+k*sizeof(Leaf))/64);
            }
        }
    }
    for (unsigned k=0; k<count; ++k)
        for (unsigned j=0; j<4; ++j)
            data.leaves[k].SetData(V(k,k<4 && j==3 ? 9 : 4*j,0),V(j==1 ? 2 : 1,0,0),V(0,2,0),I(4*k+j),j);

    Tree tree;
    tree.triCount = tree.idxCount = 4*count;
    tree.usedBlocks = tree.allocatedBlocks = sizeof(Data)/64;
    tree.aabbMin = V(-1,-1,0);
    tree.aabbMax = V(count+2,14,0);
    tree.bvh4Data = reinterpret_cast<typename Tree::CacheLine*>(&data);
    if (!tree.Save(path)) std::abort();
    std::ifstream file(path, std::ios::binary);
    std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
    emit(uint32_t(bytes.size()));
    if (std::fwrite(bytes.data(),1,bytes.size(),stdout) != bytes.size()) std::abort();

    for (int oct=0; oct<8; ++oct) {
        const V d((oct&1)?0.125:-0.125,(oct&2)?0.25:-0.25,(oct&4)?1:-1);
        // Row zero isolates one leaf at a time, plus a complete miss.
        // Row one overlaps adjacent leaves at exactly equal distances.
        // Row three resumes from a completely empty slab mask.
        for (unsigned row : {0u,1u,3u})
        for (unsigned x=(row==1); x<=count-(row==1); ++x) {
            impl::Ray<F,I> ray(V(x+F(.25)-4*d.x,4*row+F(.25)-4*d.y,-4*d.z),d,F(8));
            ray.instIdx = 73;
            ray.hit.prim = 2048; ray.hit.inst = 42;
            ray.hit.u = F(-0.5); ray.hit.v = F(0.25);
            emit(uint8_t(tree.IsOccluded(ray)));
            emit(int32_t(tree.Intersect(ray)));
            emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
            emit(ray.hit.prim); emit(ray.hit.inst);
        }
    }
    tree.bvh4Data = nullptr;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    run<float,uint32_t,bvhvec3>(argv[1]);
    run<double,uint64_t,bvhdbl3>(argv[1]);
}
