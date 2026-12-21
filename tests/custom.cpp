// Drive the untouched example's own Init, Tick and Shutdown without opening
// a window. No key input during the first frame.
#define FENSTER_H
#define NO_THREADED_BUILDS
#define TINYBVH_NO_SIMD
struct fenster {int keys[256]={};};
#ifdef WIDE
#include "examples/tiny_bvh_custom_double.cpp"
#else
#include "examples/tiny_bvh_custom.cpp"
#endif
int main(int, char**argv){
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
