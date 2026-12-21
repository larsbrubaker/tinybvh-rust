// Run the pinned scene and example code headlessly, including the space-bar voxel view.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#define FENSTER_H
#define TINYBVH_NO_SIMD
#define TINYSCENE_IMPLEMENTATION
struct fenster { int keys[256] = {}; };
void fenster_update_title(fenster*, const char*) {}
bool space;
int GetAsyncKeyState(int) { return space; }
#include "examples/tiny_bvh_foliage.cpp"

FILE* out;
template<class T> void emit(T x) {
    if (fwrite(&x, sizeof(x), 1, out) != 1) abort();
}
void vector3(bvhvec3 v) { emit(v.x); emit(v.y); emit(v.z); }

int main(int argc, char** argv) {
    if (argc < 2 || !(out = fopen(argv[1], "wb"))) return 1;
    // The harness runs in a private directory with copies of the input files.
    if (argc == 3) Shutdown(); // write the default pose to camera.bin
    Init();
    scene.UpdateSceneGraph(0);
    emit(uint32_t(scene.textures.size()));
    for (auto tex: scene.textures) {
        emit(uint32_t(tex->width)); emit(uint32_t(tex->height));
        if (fwrite(tex->idata, 4, tex->width * tex->height, out) != size_t(tex->width * tex->height)) abort();
    }
    emit(uint32_t(scene.materials.size()));
    for (auto m: scene.materials) {
        emit(int32_t(m->color.textureID)); emit(int32_t(m->normals.textureID));
    }
    emit(uint32_t(scene.meshPool.size()));
    for (auto mesh: scene.meshPool) {
        printf("%zu triangles\n", mesh->triangles.size());
        emit(uint32_t(mesh->triangles.size()));
        for (auto& t: mesh->triangles) {
            emit(uint32_t(t.material));
            vector3(t.vertex0); vector3(t.vertex1); vector3(t.vertex2);
            vector3(t.vN0); vector3(t.vN1); vector3(t.vN2);
            emit(t.u0); emit(t.v0); emit(t.u1); emit(t.v1); emit(t.u2); emit(t.v2);
            emit(t.Nx); emit(t.Ny); emit(t.Nz);
            vector3(t.T); vector3(t.B);
        }
        emit(uint32_t(mesh->omaps != nullptr));
        if (mesh->omaps) for (size_t i=0; i<mesh->triangles.size()*32; ++i) emit(mesh->omaps[i]);
    }
    emit(uint32_t(scene.instPool.size()));
    for (auto& inst: scene.instPool) {
        emit(inst.blasIdx);
        for (int i=0; i<16; i++) emit(inst.transform[i]);
    }
    fenster f;
    UpdateCamera(0, f);
    for (int y=0; y<SCRHEIGHT; y+=5) for (int x=0; x<SCRWIDTH; x+=5) {
        float u=float(x)/SCRWIDTH, v=float(y)/SCRHEIGHT;
        Ray r(eye, tinybvh_normalize(p1 + u*(p2-p1) + v*(p3-p1) - eye));
        vector3(r.D);
        emit(int32_t(scene.tlas->Intersect(r)));
        emit(r.hit.t);
        if (r.hit.t < 10000) {
            emit(r.hit.u); emit(r.hit.v); emit(r.hit.prim); emit(r.hit.inst);
            bvhvec3 albedo, N, iN;
            float alpha;
            GetShadingData(r, albedo, alpha, N, iN);
            vector3(albedo); emit(alpha); vector3(N); vector3(iN);
        }
        Ray primary(eye, r.D);
        vector3(Trace(primary, false));
    }
    std::vector<uint32_t> pixels(SCRWIDTH*SCRHEIGHT);
    for (int i=0; i<(argc == 3 ? 2 : 1); ++i) {
        space = i != 0;
        Tick(0, f, pixels.data());
        if (fwrite(pixels.data(), 4, pixels.size(), out) != pixels.size()) abort();
    }
    return fclose(out);
}
