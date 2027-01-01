#include <vector>
#include <cstdlib>
#include <cstring>
#include <atomic>
// Drive the untouched example's own Init, Tick and Shutdown without opening
// a window. No key input during the first frame.
#define FENSTER_H
#if !defined(CAMERA_SEQUENCE) || !defined(VIEWER)
#define NO_THREADED_BUILDS
#endif
#define TINYBVH_NO_SIMD
struct fenster {int keys[256]={};};
void fenster_update_title(fenster*,const char*){}
#if defined(PATH_TRACER)
#include "examples/tiny_bvh_pt.cpp"
#elif defined(BUNDLE)
#include "examples/tiny_bvh_raybundle.cpp"
#elif defined(VIEWER)
#ifdef WEB_FMA
#include <cmath>
#ifndef FP_FAST_FMAF
#define FP_FAST_FMAF 1
#endif
#endif
// Stub Windows-only console setup. Only call Init in an isolated directory.
struct CONSOLE_SCREEN_BUFFER_INFO { struct { int X,Y; } dwSize; };
#define AllocConsole()
#define GetConsoleScreenBufferInfo(...)
#define SetConsoleScreenBufferSize(...)
#define freopen_s(...)
#define SetWindowPos(...)
#include "examples/tiny_bvh_viewer.cpp"
#elif defined(COLLIDE)
#include "examples/tiny_bvh_collide.cpp"
#elif defined(INSTANCING) && defined(WIDE)
#include "examples/tiny_bvh_instancing_double.cpp"
#elif defined(INSTANCING)
#include "examples/tiny_bvh_instancing.cpp"
#elif defined(WIDE)
#include "examples/tiny_bvh_custom_double.cpp"
#else
#include "examples/tiny_bvh_custom.cpp"
#endif
int main(int argc, char**argv){
#ifdef COLLIDE
    // <cmath> may expose a float overload of unqualified fabs, or only
    // the legacy double function. Report the expression type before rendering.
    std::printf("fabs-width=%zu\n",sizeof(fabs(0.0f)));
#endif
#if defined(PATH_TRACER)
    Init();
    eye=bvhvec3(0,30,0);
    view=bvhvec3(-1,0,0);
    // C++ leaves constructor argument evaluation order to the compiler.
    unsigned a=47,b=47;
    bvhvec3 probe(RandomFloat(a),0,RandomFloat(a));
    printf("reversed=%d\n",probe.x!=RandomFloat(b));
    threadCount=threadCount?threadCount:1;
#elif defined(CAMERA_SEQUENCE)
    // The test runner provides a private directory for bistro_opt.bvh and camera.bin.
#ifdef VIEWER
    // Match Rust's threaded scalar configuration, including serialized flags.
    bvh.settings.useSIMDifavailable = false;
    if (argc > 2 && !std::strcmp(argv[2],"serial")) bvh.settings.enableThreading = false;
#endif
    Init();
#ifdef VIEWER
    if (argc > 2 && !std::strcmp(argv[2],"reload")) {
        bvh = BVH::Load("rust.bvh");
        if (bvh.triCount != unsigned(triCount)) return 5;
    }
#endif
#elif defined(BUNDLE)
    AddMesh("./testdata/cryteksponza.bin");
    bvh.BuildHQ(verts,triCount);
#elif defined(VIEWER)
    AddMesh("./testdata/cryteksponza.bin");
    bvh.Build(verts,triCount);
#else
    Init();
#endif
#if defined(VIEWER) || defined(PATH_TRACER)
    // Unfused arithmetic rounds this product to 1 before subtracting 1.
    volatile float above=1.0f+0x1p-23f, below=1.0f-0x1p-23f;
    std::printf("fused=%d\n",tinybvh_fma(above,below,-1.f)!=0.f);
#endif
    fenster f;
    auto buffer=new uint32_t[SCRWIDTH*SCRHEIGHT];
    Tick(0,f,buffer);
    auto file=std::fopen(argv[1],"wb");
    if(!file)return 1;
    auto count=std::fwrite(buffer,4,SCRWIDTH*SCRHEIGHT,file);
#if defined(CAMERA_SEQUENCE) || (!defined(PATH_TRACER) && !defined(BUNDLE) && !defined(VIEWER) && !defined(COLLIDE))
    // Exercise all camera axes and simultaneous turns. Keep the original
    // movement priority when two opposite keys are pressed.
    for (const char* keys : {"AWR\024\021", "DSF\023\022", "ADWSRF\024\023\021\022"}) {
        std::memset(f.keys,0,sizeof(f.keys));
        while (*keys) f.keys[int(*keys++)] = 1;
        Tick(1.f/32, f, buffer);
        if(std::fwrite(buffer,4,SCRWIDTH*SCRHEIGHT,file)!=SCRWIDTH*SCRHEIGHT)return 4;
    }
#endif
#ifdef PATH_TRACER
    Tick(0,f,buffer);
    if(std::fwrite(buffer,4,SCRWIDTH*SCRHEIGHT,file)!=SCRWIDTH*SCRHEIGHT)return 2;
#endif
#ifdef COLLIDE
    // Advance the untouched example including its TLAS rebuild every time.
    // Only start the rendering threads for the requested checkpoints.
    if(argc>2){
        const auto workers=threadCount;
        const int last=std::atoi(argv[2]);
        for(int tick=1;tick<=last;tick++){
            if(tick>1){
                const bool render=tick==2||tick==28||tick==1024;
                threadCount=render?workers:0;
                Tick(0,f,buffer);
                if(render&&std::fwrite(buffer,4,SCRWIDTH*SCRHEIGHT,file)!=SCRWIDTH*SCRHEIGHT)return 3;
            }
            uint32_t height;
            std::memcpy(&height,&inst[1].transform[7],sizeof(height));
            std::printf("height=%u\n",height);
        }
    }
#endif
    std::fclose(file);
    delete[] buffer;
#if defined(PATH_TRACER)
    free64(tris); // Shutdown would write a camera into the submodule.
#elif defined(VIEWER) || defined(BUNDLE)
#ifdef CAMERA_SEQUENCE
    Shutdown();
#endif
    free64(verts);
#else
    Shutdown();
#endif
    return count==SCRWIDTH*SCRHEIGHT?0:1;
}
