// Exercise the OpenCL native reciprocal square root over both exponent
// parities. fast_normalize uses this operation on the Apple M5.
#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <vector>
static void check(cl_int e){
    if(e){fprintf(stderr,"OpenCL error %d\n",e);std::exit(2);}
}
int main(int argc, char** argv){
    cl_platform_id platform;
    check(clGetPlatformIDs(1,&platform,nullptr));
    cl_device_id dev;
    check(clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,1,&dev,nullptr));
    char name[512]={};
    check(clGetDeviceInfo(dev,CL_DEVICE_NAME,sizeof(name),name,nullptr));
    fprintf(stderr,"OpenCL device %s\n",name);
    cl_int e;
    auto ctx=clCreateContext(nullptr,1,&dev,nullptr,nullptr,&e);check(e);
    auto queue=clCreateCommandQueue(ctx,dev,0,&e);check(e);
    const char* source=R"(
    kernel void probe(global uint* results,uint scaled){
        uint id=get_global_id(0);
        if(scaled==2u){
            // tools.cl uses 4 * PI * r0 for the diffuse azimuth.
            float phi=12.56637061436f*(id*0.00392f);
            vstore2(as_uint2((float2)(cos(phi),sin(phi))),id,results);
            return;
        }
        uint m=id&4095u;
        uint bits=scaled ? (((id>>12)+1u)<<23) | ((m<<11)|((m&1u)*2047u)) : 0x3f800000u+id;
        results[id]=as_uint(native_rsqrt(as_float(bits)));
    }
    )";
    auto program=clCreateProgramWithSource(ctx,1,&source,nullptr,&e);check(e);
    check(clBuildProgram(program,1,&dev,"-cl-std=CL1.2",nullptr,nullptr));
    auto k=clCreateKernel(program,"probe",&e);check(e);
    const uint32_t scaled=argc==1?0:(!strcmp(argv[1],"angles")?2:1);
    const size_t count=scaled==2?256:(scaled?254*4096:1<<24), bytes=count*(scaled==2?8:4);
    check(clSetKernelArg(k,1,sizeof(scaled),&scaled));
    auto out=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,bytes,nullptr,&e);check(e);
    check(clSetKernelArg(k,0,sizeof(out),&out));
    check(clEnqueueNDRangeKernel(queue,k,1,nullptr,&count,nullptr,0,nullptr,nullptr));
    std::vector<uint32_t> words(bytes/4);
    check(clEnqueueReadBuffer(queue,out,CL_TRUE,0,bytes,words.data(),0,nullptr,nullptr));
    clReleaseMemObject(out);clReleaseKernel(k);clReleaseProgram(program);
    clReleaseCommandQueue(queue);clReleaseContext(ctx);
    return fwrite(words.data(),1,bytes,stdout)==bytes?0:1;
}
