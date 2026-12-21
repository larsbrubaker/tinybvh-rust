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
    kernel void probe(global uint* results,uint mode){
        uint id=get_global_id(0);
        if(mode==6u){
            results[id]=as_uint(native_recip(as_float(0x3f800000u+id)));
            return;
        }
        if(mode==5u){
            float x=id*0x1p-18f;
            vstore2(as_uint2((float2)(cos(x),sin(x))),id,results);
            return;
        }
        if(mode==4u){
            // Recover the admissible integer multiplier from independent
            // products within each 2^-24 interval. The last intervals
            // contain only two binary32 values, so ties can remain.
            uint lo=8388608,hi=13176795;
            float start=(id?id:0.5f)*0x1p-24f;
            float end=(id+1)*0x1p-24f;
            for(uint i=0;i<256 && lo<hi;i++){
                float x=as_float(as_uint(start)+i);
                if(x>=end)break;
                float y=sinpi(x),s=x*0x1p-22f;
                uint m=convert_uint_rte(y/s);
                uint a=m-3,b=m+3;
                while(a<b && a*s<y)a++;
                while(b>a && b*s>y)b--;
                if(a*s!=y || b*s!=y){results[id]=0;return;}
                lo=max(lo,a);hi=min(hi,b);
            }
            results[id]=lo==hi?lo:0;
            return;
        }
        if(mode==3u){
            results[id]=as_uint(sinpi(id*0x1p-25f));
            return;
        }
        if(mode==2u){
            // tools.cl uses 4 * PI * r0 for the diffuse azimuth.
            float phi=12.56637061436f*(id*0.00392f);
            vstore2(as_uint2((float2)(cos(phi),sin(phi))),id,results);
            return;
        }
        uint m=id&4095u;
        uint bits=mode ? (((id>>12)+1u)<<23) | ((m<<11)|((m&1u)*2047u)) : 0x3f800000u+id;
        results[id]=as_uint(native_rsqrt(as_float(bits)));
    }
    )";
    auto program=clCreateProgramWithSource(ctx,1,&source,nullptr,&e);check(e);
    check(clBuildProgram(program,1,&dev,"-cl-std=CL1.2",nullptr,nullptr));
    auto k=clCreateKernel(program,"probe",&e);check(e);
    uint32_t mode=0;
    size_t count=1<<24;
    if(argc>1){
        if(!strcmp(argv[1],"scaled")){mode=1;count=254*4096;}
        else if(!strcmp(argv[1],"angles")){mode=2;count=256;}
        else if(!strcmp(argv[1],"sine"))mode=3;
        else if(!strcmp(argv[1],"factors")){mode=4;count=1<<23;}
        else if(!strcmp(argv[1],"sweep")){mode=5;count=1<<22;}
        else if(!strcmp(argv[1],"reciprocal")){mode=6;count=1<<23;}
        else return 2;
    }
    const size_t bytes=count*((mode==2||mode==5)?8:4);
    check(clSetKernelArg(k,1,sizeof(mode),&mode));
    auto out=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,bytes,nullptr,&e);check(e);
    check(clSetKernelArg(k,0,sizeof(out),&out));
    check(clEnqueueNDRangeKernel(queue,k,1,nullptr,&count,nullptr,0,nullptr,nullptr));
    std::vector<uint32_t> words(bytes/4);
    check(clEnqueueReadBuffer(queue,out,CL_TRUE,0,bytes,words.data(),0,nullptr,nullptr));
    clReleaseMemObject(out);clReleaseKernel(k);clReleaseProgram(program);
    clReleaseCommandQueue(queue);clReleaseContext(ctx);
    return fwrite(words.data(),1,bytes,stdout)==bytes?0:1;
}
