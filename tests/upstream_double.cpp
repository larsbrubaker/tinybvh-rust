// Run the original regression, then record exact results for the Rust port.
#define main upstream_double_main
#include "tests/tiny_bvh_double_test.cpp"
#undef main

template<class T> void emit(T x) {
    if (fwrite(&x, sizeof(x), 1, stdout) != 1) std::abort();
}

void trace(const BVH_Double& tree, RayEx ray, bool triangle) {
    emit(uint8_t(tree.IsOccluded(ray)));
    const double limit = ray.hit.t;
    emit(int32_t(tree.Intersect(ray)));
    emit(ray.hit.t);
    if (ray.hit.t < limit) {
        emit(ray.hit.prim);
        if (triangle) {
            emit(ray.hit.u);
            emit(ray.hit.v);
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 2 || upstream_double_main() != 0) return 1;
    if (!freopen(argv[1], "wb", stdout)) return 2;
    Sphere spheres[] = {{bvhdbl3(0,0,5),1}, {bvhdbl3(8,0,0),1}, {bvhdbl3(0,-7,0),1}};
    BVH_Double tree;
    tree.customUserdata = spheres;
    tree.Build(&sphereAABB, 3);
    tree.customIntersect = &sphereIntersect;
    tree.customIsOccluded = &sphereIsOccluded;
    for (const auto& sphere : spheres) {
        const auto dir = tinybvh_normalize(sphere.pos);
        for (double limit : {1e30, 3.0, tinybvh_length(sphere.pos) - 1.0})
            trace(tree, RayEx(bvhdbl3(0), dir, limit), false);
    }
    trace(tree, RayEx(bvhdbl3(0), tinybvh_normalize(bvhdbl3(0,1,1)), 1e30), false);

    bvhdbl3 vertices[144];
    uint64_t indices[11 * 11 * 6];
    int i = 0;
    for (int y = 0; y < 12; y++) for (int x = 0; x < 12; x++) {
        const int a = y * 12 + x;
        vertices[a] = bvhdbl3(x, y, 0.05 * ((x * 7 + y * 13) % 5));
        if (x < 11 && y < 11)
            for (int j : {a, a+1, a+12, a+1, a+13, a+12}) indices[i++] = j;
    }
    BVH_Double grid;
    grid.Build(vertices, indices, i/3);
    for (int y = 0; y < 40; y++) for (int x = 0; x < 40; x++)
        trace(grid, RayEx(bvhdbl3(-1.0+x/39.0*13, -1.0+y/39.0*13, -5),
                          bvhdbl3(0,0,1), 1e30), true);
}
