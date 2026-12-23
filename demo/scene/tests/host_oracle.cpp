// Only the storage and fixture transport live here. Both packing passes,
// including the non-advancing tri8Count in the copy loop, come from the pin.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

using uint = uint32_t;
#include "descriptor.inc"

constexpr uint GPU_DYNAMIC = 2, GPU_RIGID = 3, GPU_STATIC = 4;
struct float4 { float v[4]; };
using bvhvec4 = float4;
struct FatTri { uint words[48]; };
struct BVH_GPU {
    struct BVHNode { uint words[16]; };
    uint usedNodes, idxCount, triCount;
    BVHNode* bvhNode;
    struct { uint* primIdx; } bvh;
    struct { float4* data; } orderedVerts;
    uint* opmap;
};
struct BVH8_CWBVH {
    uint usedBlocks, idxCount, triCount;
    bvhvec4* bvh8Data;
    float4* bvh8Tris;
    uint* opmap;
};
static_assert(sizeof(BLASDesc) == 32 && sizeof(BVH_GPU::BVHNode) == 64);
static_assert(sizeof(float4) == 16 && sizeof(FatTri) == 192);

struct Mesh {
    struct { uint bvhType; BVH_GPU* dynamicGPU; BVH8_CWBVH* staticGPU; } blas;
    std::vector<FatTri> triangles;
    BVH_GPU binary;
    BVH8_CWBVH wide;
    std::vector<BVH_GPU::BVHNode> nodes;
    std::vector<uint> indices, maps;
    std::vector<float4> blocks, verts;
};
namespace Scene { std::vector<Mesh*> meshPool; }

// Initialize unwritten slots deterministically. No device receives the buffers.
struct Buffer {
    uint bytes;
    void* data;
    explicit Buffer(uint size) : bytes(size), data(std::calloc(1, size ? size : 1)) {
        if (!data) throw std::bad_alloc();
    }
    ~Buffer() { std::free(data); }
    void* GetHostPtr() { return data; }
};

static uint word() {
    uint v;
    if (std::fread(&v, sizeof(v), 1, stdin) != 1) std::exit(2);
    return v;
}

template<class T>
static void load(std::vector<T>& v, uint n) {
    v.resize(n);
    if (n && std::fread(v.data(), sizeof(T), n, stdin) != n) std::exit(2);
}

int main() {
    const uint count = word();
    if (count > 65536) return 2;
    std::vector<Mesh> meshes(count);
    uint64_t total = 0;
    for (auto& m : meshes) {
        const uint kind = word(), tris = word(), refs = word(), nodes = word(), maps = word();
        if (!kind) {
            if (tris || refs || nodes || maps) return 2;
            Scene::meshPool.push_back(nullptr);
            continue;
        }
        // Bound fixture sizes so the upstream uint byte counts cannot wrap.
        total += uint64_t(tris) + refs + nodes;
        if (total > 16000000 || !tris || !refs || !nodes || maps > 1) return 2;
        if (kind == GPU_STATIC) {
            load(m.blocks, nodes);
        } else if (kind == GPU_DYNAMIC || kind == GPU_RIGID) {
            load(m.nodes, nodes);
            load(m.indices, refs);
        } else return 2;
        load(m.verts, refs * (kind == GPU_STATIC ? 4 : 3));
        load(m.triangles, tris);
        load(m.maps, maps * tris * 32);
        uint* map = maps ? m.maps.data() : nullptr;
        m.binary = { nodes, refs, tris, m.nodes.data(), {m.indices.data()}, {m.verts.data()}, map };
        m.wide = { nodes, refs, tris, m.blocks.data(), m.verts.data(), map };
        m.blas = { kind, &m.binary, &m.wide };
        Scene::meshPool.push_back(&m);
    }
    Buffer *blasDesc, *blasNode2, *blasIdx, *blasTri, *blasNode8, *blasTri8, *blasOpMap, *blasFatTri;
#include "packing.inc"
    for (auto* b : {blasDesc, blasNode2, blasIdx, blasTri, blasNode8, blasTri8, blasOpMap, blasFatTri}) {
        if (std::fwrite(&b->bytes, 4, 1, stdout) != 1 ||
            std::fwrite(b->data, 1, b->bytes, stdout) != b->bytes) return 3;
        delete b;
    }
}
