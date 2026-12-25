// Keep byte guards on both sides, and vary base alignment independently
// from the lane index. Only use initialized storage for bit casts.
static void raw_lanes() {
    using namespace tinybvh;
    uint32_t seed = 0xa5901273u;
    for (int i=0; i<4096; ++i) {
        uint8_t bytes[80];
        for (auto& b : bytes) {
            seed = seed * 1664525u + 1013904223u;
            b = uint8_t(seed >> 24);
            emit(b);
        }
        uint8_t* base = bytes + 1 + (i % 8);
        const size_t lane = (i/8) % 16;
        const uint32_t special[] = {0, 0x80000000u, 1, 0x80000001u, 0x7f800000u,
                                    0xff800000u, 0x7fc12345u, 0xffc54321u};
        const uint32_t word = i<1024 ? special[i/128] : seed;
        const int32_t signed_word = tinybvh_bitcast<int32_t>(word);
        emit(word);
        emit(tinybvh_as_float(word));
        emit(tinybvh_as_float(signed_word));
        const float f = tinybvh_getlane_f(base,lane);
        emit(f); emit(tinybvh_as_uint(f)); emit(tinybvh_as_int(f));
        emit(tinybvh_getlane_u(base,lane));
        const size_t wide = lane/2;
        emit(tinybvh_bitcast<uint64_t>(tinybvh_getlane_d(base,wide)));
        tinybvh_setlane_f(base,lane,tinybvh_as_float(word));
        for (auto b : bytes) emit(b);
        tinybvh_setlane_u(base,lane^1,~word);
        for (auto b : bytes) emit(b);
        emit(tinybvh_bitcast<uint64_t>(tinybvh_getlane_d(base,wide)));
    }
}
