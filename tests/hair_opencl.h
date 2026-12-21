#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#include <vector>
static void check(cl_int status){
    if(status){fprintf(stderr,"OpenCL error %d\n",status);std::exit(2);}
}
static void render(const BVH_GPU& bvh,const char* mode){
    size_t height=!strcmp(mode,"full")?720:36;
    size_t sizes[]={height*16/9,height};
    size_t count=sizes[0]*sizes[1];
    cl_platform_id platform;
    check(clGetPlatformIDs(1,&platform,nullptr));
    cl_device_id dev;
    check(clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,1,&dev,nullptr));
    char name[256]={};
    check(clGetDeviceInfo(dev,CL_DEVICE_NAME,sizeof(name),name,nullptr));
    fprintf(stderr,"OpenCL device %s\n",name);
    cl_int e;
    auto ctx=clCreateContext(nullptr,1,&dev,nullptr,nullptr,&e);check(e);
    auto q=clCreateCommandQueue(ctx,dev,0,&e);check(e);
    const char* src=
#include "hair_kernel.inc"
    ;
    auto pg=clCreateProgramWithSource(ctx,1,&src,nullptr,&e);check(e);
    e=clBuildProgram(pg,1,&dev,"-cl-std=CL1.2",nullptr,nullptr);
    if(e){
        char log[16384]={};
        clGetProgramBuildInfo(pg,dev,CL_PROGRAM_BUILD_LOG,sizeof(log),log,nullptr);
        fprintf(stderr,"%s\n",log);check(e);
    }
    auto k=clCreateKernel(pg,"Render",&e);check(e);
    int arg=0;
    for(auto p:{rd.eye,rd.p0,rd.p1,rd.p2})check(clSetKernelArg(k,arg++,sizeof(p),&p));
    std::vector<cl_mem> buffers;
    auto add=[&](size_t bytes,void* p=nullptr){
        auto flags=p?(CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR):CL_MEM_READ_WRITE;
        auto b=clCreateBuffer(ctx,flags,bytes,p,&e);check(e);
        check(clSetKernelArg(k,arg++,sizeof(b),&b));
        buffers.push_back(b);
    };
    std::vector<uint32_t> out(count*12);
    add(out.size()*4);add(count*4);
    add(bvh.usedNodes*sizeof(*bvh.bvhNode),bvh.bvhNode);
    add(strandCount*4,bvh.bvh.primIdx);
    add(strandCount*sizeof(Strand),strands);
    add(offset*sizeof(bvhvec4),vertPool);
    check(clEnqueueNDRangeKernel(q,k,2,nullptr,sizes,nullptr,0,nullptr,nullptr));
    check(clEnqueueReadBuffer(q,buffers[0],CL_TRUE,0,out.size()*4,out.data(),0,nullptr,nullptr));
    send(out.data(),out.size());
    for(auto b:buffers)clReleaseMemObject(b);
    clReleaseKernel(k);clReleaseProgram(pg);clReleaseCommandQueue(q);clReleaseContext(ctx);
}
