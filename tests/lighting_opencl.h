// Run the original three-iteration wavefront pipeline. OpenCL 1.2 needs
// explicit scene arguments and a buffer for the three global atomic counters.
static std::string lighting_source(const std::string& wave){
    auto section=[](const std::string& s,const char* start,const char* end){
        auto i=s.find(start);
        return s.substr(i,s.find(end,i)-i);
    };
    auto tools=read_kernel("kernels/tools.cl");
    auto code=section(tools,"// Common constants","// Xor32 RNG")+
        section(tools,"// Color conversion","// TransformPoint")+
        section(wave,"const float3 lightColor","#include")+
        section(wave,"// Blue noise interface","// PathState")+
        section(wave,"// Potential contribution","// atomic counter management")+
        section(wave,"// clear accumulator","// primary ray generation")+
        section(wave,"// lightpdf:","// finalize:");
    code.insert(code.find("const float3 lightColor"),"constant ");
    code.insert(code.find("const float3 lightPos"),"constant ");
    const std::string counts="global volatile int* counters";
    auto insert=[&](const char* key,const std::string& args){
        code.insert(code.find(key)+strlen(key),args);
    };
    insert("float2 Noise(","global const uint* blueNoise,");
    insert("void kernel UpdateCounters1(",counts);
    insert("void kernel UpdateCounters2(",counts);
    insert("void kernel Shade(",counts+", global struct Instance* instances, global const float4* dragonVerts, global const uint* blueNoise, uint height, uint frameIdx,");
    insert("void kernel Connect(",scene_args+", "+counts+",");
    insert("if (isoccluded_tlas(","dragonNodes,dragonTris,tlasNodes,tlasIdx,instances,");
    for(int i=0;i<=1;++i){
        std::string key="noise"+std::to_string(i)+" = Noise(";
        insert(key.c_str(),"blueNoise,");
    }
    return R"(
#define extendTasks counters[0]
#define shadeTasks counters[1]
#define connectTasks counters[2]
#define bistroVerts dragonVerts
)"+code+"\n";
}
static void lighting(cl_context ctx,cl_command_queue queue,cl_program program,cl_kernel gen,cl_kernel trace,
                     const std::vector<cl_mem>& scene,cl_mem primary,const size_t* size,bool parallel){
    const size_t n=size[0]*size[1],workers=16384,group=64,one=1;
    std::vector<cl_mem> buffers;
    std::vector<cl_kernel> kernels;
    cl_int e;
    auto allocate=[&](size_t bytes,void* p=nullptr){
        auto flags=p?CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR:CL_MEM_READ_WRITE;
        auto b=clCreateBuffer(ctx,flags,bytes,p,&e);check(e);buffers.push_back(b);return b;
    };
    auto create=[&](const char* name){
        auto k=clCreateKernel(program,name,&e);check(e);kernels.push_back(k);return k;
    };
    auto arg=[](cl_kernel k,int i,auto v){check(clSetKernelArg(k,i,sizeof(v),&v));};
    auto run=[&](cl_kernel k){check(clEnqueueNDRangeKernel(queue,k,1,nullptr,&workers,&group,0,nullptr,nullptr));};
    auto update=[&](cl_kernel k){check(clEnqueueNDRangeKernel(queue,k,1,nullptr,&one,nullptr,0,nullptr,nullptr));};
    std::vector<uint32_t> noise(128*128*8);
    if(!std::ifstream("testdata/blue_noise_128x128x8_2d.raw",std::ios::binary).read((char*)noise.data(),noise.size()*4))std::abort();
    auto second=allocate(n*64),shadow=allocate(n*3*48),sums=allocate(n*16),pixels=allocate(n*4);
    auto mesh=allocate(triCount*48,verts),blue=allocate(noise.size()*4,noise.data());
    auto tasks=scene.back();
    auto shade=create("Shade"),connect=create("Connect"),finish=create("Finalize");
    auto u1=create("UpdateCounters1"),u2=create("UpdateCounters2");
    arg(u1,0,tasks);arg(u2,0,tasks);
    arg(shade,0,tasks);arg(shade,1,scene[4]);arg(shade,2,mesh);arg(shade,3,blue);
    arg(shade,4,uint32_t(size[1]));arg(shade,6,sums);arg(shade,9,shadow);
    for(int i=0;i<6;++i)arg(connect,i,scene[i]);
    arg(connect,6,sums);arg(connect,7,shadow);
    arg(finish,0,sums);arg(finish,2,pixels);
    auto clear=create("Clear");
    arg(clear,0,sums);
    check(clEnqueueNDRangeKernel(queue,clear,1,nullptr,&n,nullptr,0,nullptr,nullptr));
    std::vector<uint32_t> out(n);
    // Connect decrements the queue and uses a non-atomic +=. Process depth
    // ranges in reverse order to reproduce a single worker. Within each
    // range, each pixel has at most one contribution, so parallelism is safe.
    auto range=allocate(n*48);
    for(uint32_t sample=1;sample<=5;++sample){
        int counts[]={int(n),int(n),0};
        check(clEnqueueWriteBuffer(queue,tasks,CL_TRUE,0,12,counts,0,nullptr,nullptr));
        arg(gen,5,sample*19191u);
        check(clEnqueueNDRangeKernel(queue,gen,2,nullptr,size,nullptr,0,nullptr,nullptr));
        arg(shade,5,sample);arg(shade,10,sample-1);
        auto in=primary,next=second;
        int ends[4]={};
        for(int depth=0;depth<3;++depth){
            arg(trace,6,in);run(trace);update(u1);
            arg(shade,7,in);arg(shade,8,next);run(shade);update(u2);
            if(!parallel)check(clEnqueueReadBuffer(queue,tasks,CL_TRUE,8,4,&ends[depth+1],0,nullptr,nullptr));
            std::swap(in,next);
        }
        if(parallel)run(connect);
        else if(n==64*36)update(connect);
        else for(int d=2;d>=0;--d){
            const int count=ends[d+1]-ends[d];
            if(count<0||count>int(n))std::abort();
            if(count==0)continue;
            check(clEnqueueCopyBuffer(queue,shadow,range,ends[d]*48,0,count*48,0,nullptr,nullptr));
            check(clEnqueueWriteBuffer(queue,tasks,CL_TRUE,8,4,&count,0,nullptr,nullptr));
            arg(connect,7,range);run(connect);
        }
        arg(finish,1,1.f/sample);
        check(clEnqueueNDRangeKernel(queue,finish,2,nullptr,size,nullptr,0,nullptr,nullptr));
        check(clEnqueueReadBuffer(queue,pixels,CL_TRUE,0,n*4,out.data(),0,nullptr,nullptr));
        emit(out.data(),n);
    }
    for(auto k:kernels)clReleaseKernel(k);
    for(auto b:buffers)clReleaseMemObject(b);
}
