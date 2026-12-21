// Optional device oracle. OpenCL 1.2 has no program-scope mutable pointers.
// Pass the five scene buffers as parameters instead, keeping the original
// traversal bodies and using the same dragon for both slots as gpu2 does.
#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#include <sstream>

static std::string read_kernel(const char* path) {
    std::ifstream file(path);
    if(!file)std::abort();
    std::ostringstream data;
    data<<file.rdbuf();
    return data.str();
}
static const std::string scene_args=R"(
        global const float4* dragonNodes, global const float4* dragonTris,
        global struct BVHNode* tlasNodes, global uint* tlasIdx,
        global struct Instance* instances)";
static std::string source(){
    const auto wave=read_kernel("kernels/wavefront2.cl");
    auto tools=read_kernel("kernels/tools.cl");
    const auto traverse=read_kernel("kernels/traverse.cl");
    auto top=read_kernel("kernels/traverse_tlas.cl");
    // OpenCL 1.2 requires explicit address spaces for the matrix pointers.
    for(auto* s:{&top,&tools}){
        const char* type=s==&top?"const struct Instance* inst":"const float* T";
        for(auto pos=s->find(type);pos!=std::string::npos;pos=s->find(type,pos+8))
            s->insert(pos,"global ");
    }
    const auto& args=scene_args;
    for(auto name:{"float4 traverse_tlas(","bool isoccluded_tlas("})
        top.insert(top.find(name)+strlen(name),args+", ");
    auto section=[](const std::string& s,const char* a,const char* b){
        auto i=s.find(a);
        return s.substr(i,s.find(b,i)-i);
    };
    return std::string("#pragma OPENCL FP_CONTRACT OFF\n#define DEPRECATED_TLAS_PATH\n")+
        "#define bistroNodes dragonNodes\n#define bistroTris dragonTris\n"+
        section(traverse,"struct BVHNode","// Includes for traversal")+
        section(wave,"struct Instance","// rendering parameters")+
        section(tools,"// TransformPoint","// AGX tone")+
        read_kernel("kernels/traverse_cwbvh.cl")+"\n"+top+
        "\nkernel void probe("+args+R"(, global const float4* rays, global uint* output){
            uint i=get_global_id(0);
            float4 o=rays[3*i],d=rays[3*i+1],inv=rays[3*i+2];
            float4 h=traverse_tlas(dragonNodes,dragonTris,tlasNodes,tlasIdx,instances,o,d,inv,1e30f,0);
            vstore4(as_uint4(h),0,output+5*i);
            output[5*i+4]=isoccluded_tlas(dragonNodes,dragonTris,tlasNodes,tlasIdx,instances,o,d,inv,d.w);
        })";
}
static void check(cl_int code){
    if(code){fprintf(stderr,"OpenCL error %d\n",code);std::exit(3);}
}
static void finalize(cl_context ctx,cl_command_queue queue,cl_program program){
    cl_int e;
    auto k=clCreateKernel(program,"Finalize",&e);check(e);
    const size_t size[]={256,1};
    float colors[256][4]={};
    uint32_t pixels[256];
    auto a=clCreateBuffer(ctx,CL_MEM_READ_ONLY,sizeof(colors),nullptr,&e);check(e);
    auto b=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,sizeof(pixels),nullptr,&e);check(e);
    check(clSetKernelArg(k,0,sizeof(a),&a));
    check(clSetKernelArg(k,2,sizeof(b),&b));
    for(int samples:{1,2,3,5,7,31,257,4095}){
        float scale=1.f/samples;
        for(int i=0;i<256;++i){
            float v=float(i)/255.f;
            float sum=v*v*samples;
            colors[i][0]=std::nextafter(sum,0.f);
            colors[i][1]=sum;
            colors[i][2]=std::nextafter(sum,1e30f);
        }
        check(clSetKernelArg(k,1,sizeof(scale),&scale));
        check(clEnqueueWriteBuffer(queue,a,CL_TRUE,0,sizeof(colors),colors,0,nullptr,nullptr));
        check(clEnqueueNDRangeKernel(queue,k,2,nullptr,size,nullptr,0,nullptr,nullptr));
        check(clEnqueueReadBuffer(queue,b,CL_TRUE,0,sizeof(pixels),pixels,0,nullptr,nullptr));
        emit(pixels,256);
    }
    clReleaseMemObject(a);clReleaseMemObject(b);clReleaseKernel(k);
}
#include "generate_opencl.h"
static int device(const std::vector<Probe>& rays,const char* mode=""){
    cl_platform_id platform;
    check(clGetPlatformIDs(1,&platform,nullptr));
    cl_device_id dev;
    check(clGetDeviceIDs(platform,CL_DEVICE_TYPE_ALL,1,&dev,nullptr));
    char name[512]={};
    check(clGetDeviceInfo(dev,CL_DEVICE_NAME,sizeof(name),name,nullptr));
    fprintf(stderr,"OpenCL device %s\n",name);
    cl_int e;
    auto ctx=clCreateContext(nullptr,1,&dev,nullptr,nullptr,&e); check(e);
    auto queue=clCreateCommandQueue(ctx,dev,0,&e); check(e);
    const auto wave=read_kernel("kernels/wavefront2.cl");
    const auto start=wave.find("void kernel Finalize(");
    auto text=source()+generate_source(wave)+"\n"+wave.substr(start,wave.find("}",start)-start+1);
    if(strstr(mode,"render"))text+=lighting_source(wave);
#ifdef CWBVH_COMPRESSED_TRIS
    text="#define CWBVH_COMPRESSED_TRIS\n"+text;
#endif
    auto code=text.c_str();
    auto program=clCreateProgramWithSource(ctx,1,&code,nullptr,&e); check(e);
    e=clBuildProgram(program,1,&dev,"-cl-std=CL1.2",nullptr,nullptr);
    if(e){
        size_t size;
        clGetProgramBuildInfo(program,dev,CL_PROGRAM_BUILD_LOG,0,nullptr,&size);
        std::vector<char> log(size+1);
        clGetProgramBuildInfo(program,dev,CL_PROGRAM_BUILD_LOG,size,log.data(),nullptr);
        fprintf(stderr,"%s\n",log.data());check(e);
    }
    if(rays.empty()){
        if(!strcmp(mode,"finalize"))finalize(ctx,queue,program);
        else generate(ctx,queue,program,mode);
        clReleaseProgram(program);clReleaseCommandQueue(queue);clReleaseContext(ctx);
        return 0;
    }
    auto k=clCreateKernel(program,"probe",&e);check(e);
    std::vector<cl_mem> buffers;
    auto bind=[&](const void* p,size_t n){
        auto b=clCreateBuffer(ctx,p?CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR:CL_MEM_WRITE_ONLY,
                              n,const_cast<void*>(p),&e);
        check(e);check(clSetKernelArg(k,buffers.size(),sizeof(b),&b));buffers.push_back(b);
    };
    size_t n=rays.size();
    std::vector<uint32_t> out(n*5);
    bind(dragon.bvh8Data,dragon.usedBlocks*16);
    bind(dragon.bvh8Tris,dragon.usedTriBlocks*16);
    bind(tlas.bvhNode,tlas.usedNodes*64);
    bind(tlas.bvh.primIdx,DRAGONS*4);
    bind(instance,sizeof(instance));
    bind(rays.data(),n*sizeof(Probe));
    bind(nullptr,out.size()*4);
    check(clEnqueueNDRangeKernel(queue,k,1,nullptr,&n,nullptr,0,nullptr,nullptr));
    check(clEnqueueReadBuffer(queue,buffers.back(),CL_TRUE,0,out.size()*4,out.data(),0,nullptr,nullptr));
    emit(out.data(),out.size());
    for(auto b:buffers)clReleaseMemObject(b);
    clReleaseKernel(k);clReleaseProgram(program);clReleaseCommandQueue(queue);clReleaseContext(ctx);
    return 0;
}
