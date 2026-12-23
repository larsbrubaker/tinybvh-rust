// Run from cpp-reference. Empty stdin checks device compilation. Otherwise
// supply the eleven buffers below, each prefixed with its little-endian u32
// byte count. This test helper expects trusted, internally consistent scenes.
#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static void check(cl_int e) {
    if (e) { std::fprintf(stderr, "OpenCL error %d\n", e); std::exit(3); }
}
static std::string read_kernel(const char* path) {
    std::ifstream file(path);
    if (!file) { std::perror(path); std::exit(2); }
    // traverse_bvh2.cl begins with a UTF-8 BOM. It cannot appear in
    // the middle of the concatenated OpenCL source.
    std::string result{std::istreambuf_iterator<char>(file), {}};
    if (result.compare(0, 3, "\xef\xbb\xbf") == 0) result.erase(0, 3);
    return result;
}
static std::string section(const std::string& src, const char* begin, const char* end) {
    const auto a = src.find(begin), b = src.find(end, a);
    if (a == std::string::npos || b == std::string::npos) std::abort();
    return src.substr(a, b - a);
}

static std::string source(bool precomputed) {
    // OpenCL 1.2 requires kernel arguments in place of the mutable global
    // pointers in raytracer.cl and explicit global matrix pointer types.
    const std::string args = R"(
        global const struct BVHNode* tlasNodes, global const uint* tlasIdx,
        global const struct Instance* instances, global const struct BLASDesc* blasDesc,
        global const struct BVHNode* blasNodes, global const uint* blasIdx,
        global const float4* blasTris, global const float4* blasCWNodes,
        global const float4* blasTri8, global const uint* blasOpMap)";
    const auto ray = read_kernel("kernels/raytracer.cl");
    auto tools = section(read_kernel("kernels/tools.cl"), "// TransformPoint", "// AGX tone");
    auto top = read_kernel("kernels/traverse_tlas.cl");
    for (auto* s : {&top, &tools}) {
        const char* type = s == &top ? "const struct Instance* inst" : "const float* T";
        for (auto pos = s->find(type); pos != std::string::npos; pos = s->find(type, pos + 8))
            s->insert(pos, "global ");
    }
    for (auto name : {"float4 traverse_tlas(", "bool isoccluded_tlas("})
        top.insert(top.find(name) + std::strlen(name), args + ", ");
    return std::string("#pragma OPENCL FP_CONTRACT OFF\n") +
        (precomputed ? "#define CWBVH_COMPRESSED_TRIS\n" : "") +
        section(ray, "struct Ray", "struct FatTri") +
        section(ray, "struct BLASDesc", "// buffers") +
        section(ray, "// Low-level CWBVH", "#include") + tools +
        read_kernel("kernels/traverse_bvh2.cl") + "\n" +
        read_kernel("kernels/traverse_cwbvh.cl") + "\n" + top +
        "\nkernel void probe(" + args + R"(, global const float4* rays, global uint* output) {
            uint i = get_global_id(0), steps = 0;
            float4 o = rays[3*i], d = rays[3*i+1], inv = rays[3*i+2];
            float4 hit = traverse_tlas(tlasNodes,tlasIdx,instances,blasDesc,blasNodes,
                blasIdx,blasTris,blasCWNodes,blasTri8,blasOpMap,o,d,inv,o.w,&steps);
            vstore4(as_uint4(hit), 0, output + 6*i);
            output[6*i+4] = isoccluded_tlas(tlasNodes,tlasIdx,instances,blasDesc,blasNodes,
                blasIdx,blasTris,blasCWNodes,blasTri8,blasOpMap,o,d,inv,d.w);
            output[6*i+5] = steps;
        })";
}

static void execute(cl_context ctx, cl_command_queue queue, cl_kernel kernel) {
    std::vector<cl_mem> buffers;
    auto bind = [&](void* p, size_t size) {
        cl_int e;
        const auto flags = p ? CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR : CL_MEM_WRITE_ONLY;
        auto b = clCreateBuffer(ctx, flags, size, p, &e);
        check(e);
        check(clSetKernelArg(kernel, buffers.size(), sizeof(b), &b));
        buffers.push_back(b);
    };
    uint32_t bytes = 0;
    for (unsigned i = 0; i < 11; ++i) {
        unsigned char len[4];
        const auto got = std::fread(len, 1, 4, stdin);
        if (!i && !got && std::feof(stdin)) return;
        if (got != 4) std::exit(2);
        bytes = 0;
        for (unsigned j = 0; j < 4; ++j) bytes |= uint32_t(len[j]) << (8*j);
        // Unused optional arrays still need a valid OpenCL argument.
        std::vector<unsigned char> data(bytes ? bytes : 16);
        if (std::fread(data.data(), 1, bytes, stdin) != bytes) std::exit(2);
        bind(data.data(), data.size());
    }
    if (!bytes || bytes % 48) std::exit(2);
    size_t n = bytes / 48;
    std::vector<uint32_t> out(6*n);
    bind(nullptr, out.size()*4);
    check(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &n, nullptr, 0, nullptr, nullptr));
    check(clEnqueueReadBuffer(queue, buffers.back(), CL_TRUE, 0, out.size()*4,
                              out.data(), 0, nullptr, nullptr));
    for (auto b : buffers) clReleaseMemObject(b);
    if (std::fwrite(out.data(), 4, out.size(), stdout) != out.size()) std::exit(2);
}

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--edges"))) return 2;
    cl_platform_id platform;
    cl_device_id dev;
    check(clGetPlatformIDs(1, &platform, nullptr));
    check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &dev, nullptr));
    char name[512]{};
    check(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name), name, nullptr));
    std::fprintf(stderr, "OpenCL device %s\n", name);
    cl_int e;
    auto ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e); check(e);
    auto queue = clCreateCommandQueue(ctx, dev, 0, &e); check(e);
    const auto text = source(argc == 1);
    const char* code = text.c_str();
    auto program = clCreateProgramWithSource(ctx, 1, &code, nullptr, &e); check(e);
    e = clBuildProgram(program, 1, &dev, "-cl-std=CL1.2", nullptr, nullptr);
    if (e) {
        size_t size;
        check(clGetProgramBuildInfo(program, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size));
        std::vector<char> log(size+1);
        check(clGetProgramBuildInfo(program, dev, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr));
        std::fprintf(stderr, "%s\n", log.data());
        check(e);
    }
    auto kernel = clCreateKernel(program, "probe", &e); check(e);
    execute(ctx, queue, kernel);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);
}
