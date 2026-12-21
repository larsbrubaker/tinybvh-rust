#include "lighting_opencl.h"
// Bind the original SetRenderData camera globals as OpenCL 1.2 arguments.
static std::string generate_source(const std::string& wave){
    const auto tools=read_kernel("kernels/tools.cl");
    auto between=[](const std::string& s,const char* a,const char* b){
        auto start=s.find(a);
        return s.substr(start,s.find(b,start)-start);
    };
    auto body=between(wave,"void kernel Generate(","// extend:");
    body.insert(body.find("uint frameSeed"),"float4 eye,float4 p0,float4 p1,float4 p2,");
    // A separate entry point observes the vector before fast_normalize.
    // Keep Generate intact, since adding math to it may alter device rounding.
    auto plane=body;
    plane.replace(plane.find("Generate("),8,"CameraPlane");
    plane.insert(plane.rfind('}'),"float3 v0=P.xyz-eye.xyz; raysOut[id].D=(float4)(v0,dot(v0,v0));");
    auto extend=between(wave,"void kernel Extend(","// lightpdf:");
    extend.insert(extend.find("global struct PathState"),scene_args+", global volatile int* tasks,");
    extend.insert(extend.find("traverse_tlas(")+strlen("traverse_tlas("),
        "dragonNodes,dragonTris,tlasNodes,tlasIdx,instances,");
    return "\n"+between(tools,"uint WangHash","// Color conversion")+
        between(wave,"#define PATH_LAST_SPECULAR","struct Instance")+
        between(wave,"struct PathState","// Potential contribution")+body+plane+"\n#define extendTasks (*tasks)\n"+extend+"\n#undef extendTasks\n";
}
static void generate(cl_context ctx,cl_command_queue queue,cl_program program,const char* mode){
    const bool full=strstr(mode,"full"),extend=!strncmp(mode,"extend",6);
    const bool plane=!strcmp(mode,"plane"),render=strstr(mode,"render"),parallel=strstr(mode,"parallel");
    cl_int e;
    auto k=clCreateKernel(program,plane?"CameraPlane":"Generate",&e);check(e);
    const size_t size[]={full?1280u:64u,full?720u:36u};
    std::vector<bvhvec4> output(size[0]*size[1]*4);
    const size_t bytes=output.size()*sizeof(bvhvec4);
    auto a=clCreateBuffer(ctx,CL_MEM_READ_WRITE,bytes,nullptr,&e);check(e);
    check(clSetKernelArg(k,0,sizeof(a),&a));
    cl_kernel trace=nullptr;
    std::vector<cl_mem> scene;
    if(extend){
        trace=clCreateKernel(program,"Extend",&e);check(e);
        auto bind=[&](const void* data,size_t n){
            auto flags=data?CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR:CL_MEM_READ_WRITE;
            auto buf=clCreateBuffer(ctx,flags,n,const_cast<void*>(data),&e);check(e);
            check(clSetKernelArg(trace,scene.size(),sizeof(buf),&buf));scene.push_back(buf);
        };
        bind(dragon.bvh8Data,dragon.usedBlocks*16);
        bind(dragon.bvh8Tris,dragon.usedTriBlocks*16);
        bind(tlas.bvhNode,tlas.usedNodes*64);
        bind(tlas.bvh.primIdx,DRAGONS*4);
        bind(instance,sizeof(instance));
        bind(nullptr,12);
        check(clSetKernelArg(trace,scene.size(),sizeof(a),&a));
    }
    for(int i=0;i<2;++i){
        const auto eye=i?bvhvec3(7,7,-8):bvhvec3(0,30,0);
        const auto view=i?bvhvec3(0,0,1):bvhvec3(-1,0,0);
        const auto right=tinybvh_normalize(tinybvh_cross(bvhvec3(0,1,0),view));
        const auto up=.8f*tinybvh_cross(view,right), c=eye+1.2f*view;
        const bvhvec4 camera[]={bvhvec4(eye,0),bvhvec4(c-right+up,0),bvhvec4(c+right+up,0),bvhvec4(c-right-up,0)};
        for(int j=0;j<4;++j)check(clSetKernelArg(k,j+1,16,&camera[j]));
        if(render){
            if(i)lighting(ctx,queue,program,k,trace,scene,a,size,parallel);
            continue;
        }
        const uint32_t seed=(i?5:1)*19191;
        check(clSetKernelArg(k,5,4,&seed));
        check(clEnqueueNDRangeKernel(queue,k,2,nullptr,size,nullptr,0,nullptr,nullptr));
        if(extend){
            int tasks=int(size[0]*size[1]);
            check(clEnqueueWriteBuffer(queue,scene.back(),CL_TRUE,0,4,&tasks,0,nullptr,nullptr));
            const size_t workers=16384, group=64;
            check(clEnqueueNDRangeKernel(queue,trace,1,nullptr,&workers,&group,0,nullptr,nullptr));
        }
        check(clEnqueueReadBuffer(queue,a,CL_TRUE,0,bytes,output.data(),0,nullptr,nullptr));
        if(plane){
            for(size_t j=2;j<output.size();j+=4)emit(&output[j]);
        }else emit(output.data(),output.size());
    }
    if(trace)clReleaseKernel(trace);
    for(auto buf:scene)clReleaseMemObject(buf);
    clReleaseMemObject(a);clReleaseKernel(k);
}
