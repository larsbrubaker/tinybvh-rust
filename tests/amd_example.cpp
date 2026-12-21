// Capture the original Init and Tick host calls without loading an OpenCL
// library or executing device code. No device results enter the mouse ray.
#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cstdio>
#include <fstream>
#include <vector>
using namespace tinybvh;
using std::swap;

template<typename T> void emit(T value) {
    static_assert(sizeof(T) == 4);
    if (fwrite(&value, 4, 1, stdout) != 1) abort();
}
struct fenster { int x = 0, y = 0, keys[256] = {}; };
struct oclint2 { int x,y; oclint2(int x,int y):x(x),y(y){} };
enum { CL_DEVICE_MAX_COMPUTE_UNITS };
void clGetDeviceInfo(int, int, size_t, size_t* units, void*) { *units = 17; }
struct Buffer {
    static inline uint32_t next = 0;
    uint32_t index = next++;
    size_t bytes;
    void* host;
    Buffer(size_t n, void* ptr = nullptr): bytes(n),host(ptr) { emit(uint32_t(n)); }
    void CopyToDevice() { if (fwrite(host, 1, bytes, stdout) != bytes) abort(); }
};
struct Kernel {
    const char* name;
    Kernel(const char*, const char* entry):name(entry){}
    int GetDeviceID(){ return 0; }
    void arg(Buffer* b){ emit(b->index); }
    void arg(bvhvec4 p){ emit(p.x); emit(p.y); emit(p.z); emit(p.w); }
    void arg(int n){ emit(n); }
    void arg(float f){ emit(f); }
    template<class... Args> void SetArguments(Args... args){ (arg(args), ...); }
    void Run(int x, int size=0) { launch(x, 1, size); }
    void Run2D(oclint2 dim) { launch(dim.x, dim.y, 0); }
    void launch(int x, int y, int size){
        if (fwrite(name, 1, strlen(name), stdout) != strlen(name)) abort();
        emit(x); emit(y); emit(size);
    }
};
void pick(const Ray& ray, bvhvec3 point) {
    emit(ray.D.x); emit(ray.D.y); emit(ray.D.z);
    emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v); emit(ray.hit.prim);
    emit(point.x); emit(point.y); emit(point.z);
}
#include AMD_HOST
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    if (atoi(argv[1]) == 4) box32::run(); else gfx12::run();
}
