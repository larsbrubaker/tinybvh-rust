#define TINYBVH_IMPLEMENTATION
#define TINYBVH_NO_SIMD
#include "tiny_bvh.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using tinybvh::bvhvec3;
using tinybvh::BVH_DOBB;

// Send the actual binary32 inputs to Rust so only the lookup is compared.
static void check(const bvhvec3 (&basis)[3]) {
    const auto &lut = BVH_DOBB::GetLUT();
    const uint8_t rotation = lut.GetRotationForBasis(basis);
    for (auto &column : basis) for (unsigned j=0; j<3; ++j) {
        const float x = column[j];
        if (fwrite(&x, sizeof x, 1, stdout) != 1) std::abort();
    }
    if (fwrite(&rotation, 1, 1, stdout) != 1) std::abort();
}

// Rodrigues rotation expressed as three basis columns.
static void sample(double angle, double polar, double azimuth) {
    double x = sin(polar)*cos(azimuth), y = sin(polar)*sin(azimuth), z = cos(polar);
    double c = cos(angle), s = sin(angle), t = 1-c;
    check({bvhvec3(float(c+t*x*x), float(t*x*y+s*z), float(t*x*z-s*y)),
           bvhvec3(float(t*x*y-s*z), float(c+t*y*y), float(t*y*z+s*x)),
           bvhvec3(float(t*x*z+s*y), float(t*y*z-s*x), float(c+t*z*z))});
}

int main() {
    const double pi = acos(-1.0);
    for (double offset : {0.5, 0.0}) {
        for (unsigned angle=0; angle<16; ++angle)
            for (unsigned polar=0; polar<16; ++polar)
                for (unsigned az=0; az<32; ++az)
                    sample((angle+offset)*pi/16, (polar+offset)*pi/16, (az+offset)*pi/16-pi);
    }
    // Near identity and half turns the axis recovery switches algorithms.
    for (double theta : {0., 1e-5, 1e-4, 1e-3, pi-1e-3, pi-1e-4, pi-1e-5, pi})
        for (unsigned polar=0; polar<=16; ++polar)
            for (unsigned az=0; az<32; ++az)
                sample(theta, polar*pi/16, az*pi/16-pi);
    for (unsigned i=0; i<104; ++i) {
        const auto m = BVH_DOBB::GetLUTEntry(i);
        bvhvec3 basis[3];
        for (unsigned j=0; j<3; ++j)
            basis[j] = bvhvec3(m.m[0][j], m.m[1][j], m.m[2][j]);
        check(basis);
    }
}
