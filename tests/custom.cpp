#include <vector>
#include <atomic>
// Drive the untouched example's own Init, Tick and Shutdown without opening
// a window. No key input during the first frame.
#define FENSTER_H
#define NO_THREADED_BUILDS
#define TINYBVH_NO_SIMD
struct fenster {int keys[256]={};};
void fenster_update_title(fenster*,const char*){}
#if defined(COLLIDE)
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
int main(int, char**argv){
#ifdef COLLIDE
    // <cmath> may expose a float overload of unqualified fabs, or only
    // the legacy double function. Report the expression type before rendering.
    std::printf("fabs-width=%zu\n",sizeof(fabs(0.0f)));
#endif
    Init();
    fenster f;
    auto buffer=new uint32_t[SCRWIDTH*SCRHEIGHT];
    Tick(0,f,buffer);
    auto file=std::fopen(argv[1],"wb");
    if(!file)return 1;
    auto count=std::fwrite(buffer,4,SCRWIDTH*SCRHEIGHT,file);
    std::fclose(file);
    delete[] buffer;
    Shutdown();
    return count==SCRWIDTH*SCRHEIGHT?0:1;
}
