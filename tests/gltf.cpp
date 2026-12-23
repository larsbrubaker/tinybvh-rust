// Run the pinned example in a scratch directory. Only the window is replaced.
// TinyScene writes fairytale.jpeg.bin there, consumed by the Rust cache reader.
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
// Ubuntu GCC 15.2 at -O2 skips row two of flat RGBE images in
// stbi__hdr_load (the RLE fallback jumps into a nested loop). Disable
// jump threading only for stb_image. Keep TinyScene and TinyBVH at -O2.
#if defined(__GNUC__) && __GNUC__ == 15 && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("no-thread-jumps")
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#undef STB_IMAGE_IMPLEMENTATION
#define TINYSCENE_STBIMAGE_ALREADY_IMPLEMENTED
#pragma GCC pop_options
#endif
#define FENSTER_H
#define TINYBVH_NO_SIMD
#define TINYSCENE_IMPLEMENTATION
struct fenster { int keys[256] = {}; };
void fenster_update_title(fenster*, const char*) {}
#include "examples/tiny_bvh_gltf.cpp"

FILE* out;
template<class T> void emit(T v) {
    if (fwrite(&v, sizeof(v), 1, out) != 1) abort();
}
void vec(bvhvec3 v) { emit(v.x); emit(v.y); emit(v.z); }

int main(int argc, char** argv) {
    if (argc == 3 && !std::strcmp(argv[1], "--sky")) {
        tinyscene::SkyDome sky(argv[2], 1.2f);
        out = fopen("scaled.bin", "wb");
        if (!out) return 6;
        for (int i = 0; i < sky.width * sky.height; ++i) {
            const auto p = sky.pixels[i];
            emit(p.z); emit(p.y); emit(p.x);
        }
        return fclose(out);
    }
    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            tinyscene::Texture texture(argv[i], tinyscene::Texture::LINEARIZED);
            if (!texture.idata) return 5;
        }
        return 0;
    }
    out = fopen("reference.bin", "wb");
    if (!out) return 1;
    Init();
    fenster window;
    UpdateCamera(0, window);
    scene.UpdateSceneGraph(0);
    if (scene.meshPool.size() != 1 || scene.instPool.size() != 1) return 2;
    vec(eye); vec(view); vec(p1); vec(p2); vec(p3);
    for (int i = 0; i < 16; ++i) emit(scene.instPool[0].transform[i]);
    auto mesh = scene.meshPool[0];
    emit(uint32_t(mesh->triangles.size()));
    for (auto& t: mesh->triangles) {
        vec(t.vertex0); vec(t.vertex1); vec(t.vertex2);
        vec({t.Nx,t.Ny,t.Nz});
        vec(t.vN0); vec(t.vN1); vec(t.vN2); vec(t.alpha);
        emit(t.u0); emit(t.v0); emit(t.u1); emit(t.v1); emit(t.u2); emit(t.v2);
        vec(t.T); vec(t.B); emit(uint32_t(t.material));
    }
    emit(uint32_t(scene.materials.size()));
    for (auto m: scene.materials) {
        vec(m->color.value);
        for (int id: {int(m->color.textureID), int(m->normals.textureID)}) {
            emit(uint32_t(id >= 0));
            if (id < 0) continue;
            auto tex = scene.textures[id];
            emit(tex->width); emit(tex->height);
            int count = tex->PixelsNeeded(tex->width, tex->height, MIPLEVELCOUNT);
            for (int j=0; j<count; ++j) emit(tex->idata[j]);
        }
    }
    if (!scene.materials.empty()) {
        Ray through({-1.0625f, 13, -7}, {1, 0, 0});
        vec(Trace(through)); vec(through.O); emit(through.hit.t);
        scene.tlas->Intersect(through);
        emit(through.hit.prim); emit(through.hit.t);
    }
    for (int y=0; y<SCRHEIGHT; y+=5) for (int x=0; x<SCRWIDTH; x+=5) {
        float u=float(x)/SCRWIDTH, v=float(y)/SCRHEIGHT;
        Ray ray(eye, tinybvh_normalize(p1 + u*(p2-p1) + v*(p3-p1) - eye));
        vec(ray.D);
        emit(int32_t(scene.tlas->Intersect(ray)));
        emit(ray.hit.t);
        if (ray.hit.t < 10000) {
            emit(ray.hit.u); emit(ray.hit.v); emit(ray.hit.prim); emit(ray.hit.inst);
            bvhvec3 albedo, n, smooth;
            float alpha;
            GetShadingData(ray, albedo, alpha, n, smooth);
            vec(n); vec(smooth); vec(albedo); emit(alpha);
        }
        Ray primary(eye,ray.D);
        vec(Trace(primary)); vec(primary.O); emit(primary.hit.t);
    }
    std::vector<uint32_t> pixels(SCRWIDTH * SCRHEIGHT);
    Tick(1.f/60, window, pixels.data());
    if (fwrite(pixels.data(), 4, pixels.size(), out) != pixels.size()) return 3;
    // Save a second pose produced by upstream motion. Rust reconstructs
    // the frustum from camera.bin without replaying any keyboard events.
    window.keys['D'] = window.keys['W'] = window.keys[19] = window.keys[17] = 1;
    Tick(1.f/16, window, pixels.data());
    vec(eye); vec(view); vec(p1); vec(p2); vec(p3);
    if (fwrite(pixels.data(), 4, pixels.size(), out) != pixels.size()) return 4;
    Shutdown();
    return fclose(out);
}
