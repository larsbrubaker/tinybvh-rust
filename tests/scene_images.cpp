// Compare the decoder at the same channel count as TinyScene Texture::Load.
#include <cstdio>
#include <cstdint>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

int main(int argc, char** argv) {
    for (int i=1; i<argc; ++i) {
        int w=0,h=0,n=0;
        auto* pixels = stbi_load(argv[i], &w, &h, &n, 0);
        if (!pixels) return 1;
        uint32_t header[] = {uint32_t(w),uint32_t(h),uint32_t(n)};
        if (fwrite(header,4,3,stdout)!=3) return 2;
        size_t size=size_t(w)*h*n;
        if (fwrite(pixels,1,size,stdout)!=size) return 3;
        stbi_image_free(pixels);
    }
}
