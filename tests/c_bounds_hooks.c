// Exercise the C handle's copied scheduler on BuildFromBounds, including
// failed replacements. Only the binary layouts can build a TLAS.
#include "tiny_bvh_c.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

enum { N = 50000 };
static _Alignas(16) float boxes[N][8];
static _Alignas(64) tbvh_instance items[N];
static _Alignas(64) tbvh_instanced items_d[N];
static uint32_t next;

static tbvh_context base;
static int recording;
static void *request(size_t bytes, void *user) {
    (void)user;
    if (recording) {
        // Small requests are the list and atomic counter. Both have
        // language-specific representations. The three pools match exactly.
        if (bytes < N) putchar(3);
        else {
            if (bytes % N || bytes / N > 255) abort();
            putchar((int)(bytes / N));
        }
    }
    return base.alloc(bytes, base.userdata);
}

#define INSTANCE_LAYOUT(T, init, id) do { \
    uint32_t fields[] = { sizeof(T), _Alignof(T), offsetof(T, transform), \
        offsetof(T, invTransform), offsetof(T, aabbMin), offsetof(T, blasIdx), \
        offsetof(T, aabbMax), offsetof(T, mask) }; \
    fwrite(fields, sizeof fields, 1, stdout); \
    T record; init(&record, id); \
    fwrite(&record, offsetof(T, mask) + sizeof record.mask, 1, stdout); \
} while (0)

static void spawn(void (*fn)(void*), const void* args, uint32_t bytes, void* user) {
    (void)bytes; (void)user;
    putchar(1);
    fn((void*)args);
}
static void barrier(void* user) {
    (void)user;
    putchar(2);
}
static void bounds(uint32_t i, float lo[3], float hi[3], void* user) {
    (void)user;
    if (i != next++) abort();
    for (int k = 0; k < 3; ++k) {
        lo[k] = boxes[i][k];
        hi[k] = boxes[i][4+k];
        if (k == 0) lo[k] += 32, hi[k] += 32;
    }
}

static void snapshot(tbvh_bvh* h, tbvh_result status, size_t word) {
    putchar(0);
    putchar(status);
    for (int i = 0; i < 2; ++i) {
        const void* buf;
        size_t n;
        if (tbvh_get_buffer(h, i ? TBVH_BUFFER_PRIM_INDICES : TBVH_BUFFER_NODES, &buf, &n)) abort();
        uint64_t total = n;
        fwrite(&total, sizeof total, 1, stdout);
        if (!i) {
            // Slot one is unused and has no defined contents.
            if (n < 16 * word) abort();
            fwrite(buf, word, 8, stdout);
            buf = (const char*)buf + 16 * word;
            n -= 16 * word;
        }
        if (fwrite(buf, 1, n, stdout) != n) abort();
    }
}

#include "support/c_bounds_refusal.h"

int main(void) {
    INSTANCE_LAYOUT(tbvh_instance, tbvh_instance_init, UINT32_MAX);
    INSTANCE_LAYOUT(tbvh_instanced, tbvh_instanced_init, UINT64_MAX);
    tbvh_context_default(&base);
    for (uint32_t i = 0; i < N; ++i) {
        tbvh_instance_init(items+i, 0);
        tbvh_instanced_init(items_d+i, 0);
        boxes[i][0] = (i % 47) * 2;
        boxes[i][1] = (i % 23) * 2;
        boxes[i][2] = (i % 3) / 8.f;
        for (int k = 0; k < 3; ++k) {
            boxes[i][4+k] = boxes[i][k] + (k != 2);
            items[i].transform[4*k+3] = items_d[i].transform[4*k+3] = boxes[i][k] - 16;
        }
    }
    _Alignas(16) float f[3][4] = {{0}, {1,0,0,0}, {0,1,0,0}};
    double d[3][3] = {{0}, {1,0,0}, {0,1,0}};
    tbvh_geometry g = {f[0], 3, sizeof f[0], NULL, 1};
    tbvh_geometryd gd = {d[0], 3, sizeof d[0], NULL, 1};
    for (int dbl = 0; dbl < 2; ++dbl) {
        tbvh_layout layout = dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH;
        tbvh_bvh *h, *blas;
        tbvh_context ctx;
        tbvh_context_default(&ctx);
        ctx.alloc = request;
        ctx.spawn = spawn;
        ctx.barrier = barrier;
        ctx.parallel_for = NULL;
        if (tbvh_create(layout, &ctx, &h) || tbvh_create(layout, NULL, &blas)) abort();
        recording = 1;
        ctx.spawn = NULL;
        ctx.barrier = NULL;
        tbvh_build_settings s;
        tbvh_build_settings_default(&s);
        s.flags = TBVH_BUILD_THREADED | TBVH_BUILD_FULL_SWEEP;
        if (tbvh_set_build_settings(h, &s)) abort();
        if (!dbl) {
            snapshot(h, tbvh_build_custom(h, bounds, N), 4);
            if (next != N) abort();
            snapshot(h, tbvh_build_aabbs(h, boxes[0], 0), 4);
            snapshot(h, tbvh_build_aabbs(h, boxes[0], N), 4);
        }
        if (dbl ? tbvh_buildd(blas, &gd, TBVH_QUALITY_QUICK)
                : tbvh_build(blas, &g, TBVH_QUALITY_QUICK)) abort();
        for (int bad = 0; bad < 2; ++bad) {
            size_t n = bad ? 0 : N;
            tbvh_result status = dbl ? tbvh_build_tlasd(h, items_d, n, &blas, 1)
                                     : tbvh_build_tlas(h, items, n, &blas, 1);
            snapshot(h, status, dbl ? 8 : 4);
        }
        recording = 0;
        tbvh_destroy(h);
        refuse_bounds(dbl,blas,&s);
        tbvh_destroy(blas);
    }
}
