#pragma once
template<class T> void emit(T v) {
    if (fwrite(&v, sizeof(v), 1, stdout) != 1) std::abort();
}

// A reused f32 leaf has 32 bytes past its last ID which may contain data
// from an older node. Normalize only that padding on a copy before output.
template<int M, class F, class Cpu> void snapshot(Cpu& cpu) {
    emit(cpu.SAHCost(0));
    emit(cpu.usedBlocks);
    std::vector<unsigned char> bytes(size_t(cpu.usedBlocks) * 64);
    if constexpr (M == 4) memcpy(bytes.data(), cpu.bvh4Data, bytes.size());
    else memcpy(bytes.data(), cpu.bvh8Data, bytes.size());
    if constexpr (sizeof(F) == 4) {
        std::vector<uint32_t> work{0};
        while (!work.empty()) {
            const size_t offset = size_t(work.back()) * 64;
            work.pop_back();
            typename Cpu::BVHNode node;
            memcpy(&node, bytes.data() + offset, sizeof(node));
            for (uint32_t addr : node.child) {
                if (addr & 0x80000000u) continue;
                if (addr & 0x40000000u)
                    memset(bytes.data() + size_t(addr & 0x1fffffffu) * 64 + 160, 0, 32);
                else work.push_back(addr);
            }
        }
    }
    if (fwrite(bytes.data(), 1, bytes.size(), stdout) != bytes.size()) std::abort();
    using Vec = typename Cpu::Vec3;
    for (int i = 0; i < 256; i++) {
        typename Cpu::Ray r(Vec(F(i % 16) / 16, F(i / 16) / 16, 2), Vec(F(-0.), 0, -1), i % 3 ? F(4) : F(1));
        emit(uint8_t(cpu.IsOccluded(r)));
        emit(cpu.Intersect(r));
        emit(r.hit.t);
        if (r.hit.t < 4) { emit(r.hit.u); emit(r.hit.v); emit(r.hit.prim); }
    }
}
