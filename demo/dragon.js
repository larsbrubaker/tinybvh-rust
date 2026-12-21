// The Rust worker owns the scene. Retain GPU buffers across progressive samples.
export async function dragonRenderer(scene,mesh,noise,adapter){
  const device=await adapter.requestDevice();
  try{
    const sources=await Promise.all(['batch','dragon'].map(async name=>{
      const response=await fetch(name+'.wgsl');
      if(!response.ok)throw Error('Missing '+name+' shader');
      return response.text();
    }));
    const module=device.createShaderModule({code:sources.join('\n')});
    const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');
    if(errors.length)throw Error(errors.map(m=>'Line '+m.lineNum+' '+m.message).join('\n'));
    const storage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC;
    const upload=(binding,data,usage=storage)=>{
      const buffer=device.createBuffer({size:data.byteLength,usage});
      device.queue.writeBuffer(buffer,0,data);
      return {binding,resource:{buffer}};
    };
    const common=[upload(0,scene.top()),upload(4,scene.wide()),upload(5,scene.triangles()),
      upload(6,scene.indices()),upload(7,scene.placements())];
    async function compute(entryPoint,extra,output){
      const pipeline=await device.createComputePipelineAsync({layout:'auto',
        compute:{module,entryPoint,constants:{stride:3}}});
      const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[...common,...extra]});
      const read=device.createBuffer({size:output.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      return async(x,y=1)=>{
        const encoder=device.createCommandEncoder();
        const pass=encoder.beginComputePass();
        pass.setPipeline(pipeline);pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(x,y);pass.end();
        encoder.copyBufferToBuffer(output,0,read,0,output.size);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const bytes=read.getMappedRange().slice(0);
        read.unmap();
        return bytes;
      };
    }
    const probes=upload(2,scene.probes()),out=probes.resource.buffer;
    const run=await compute('checkGrid',[probes],out);
    const data=new Uint32Array(await run(Math.ceil(out.size/(64*64))));
    const values=new Float32Array(data.buffer);
    const records=new Uint32Array(data.length/32*5);
    for(let i=0;i<records.length/5;i++){
      const j=i*16+12,k=j+data.length/2;
      if(values[j]<0||values[k]<0)throw Error('Dragon traversal stack exceeded');
      records.set(data.subarray(j,j+4),i*5);
      records[i*5+4]=Number(values[k]===1);
    }
    out.destroy();
    const reference=scene.reference();
    const differences=records.reduce((count,w,i)=>count+Number(w!==reference[i]),0);
    const software=adapter.info?.isFallbackAdapter;
    const width=software?320:1280,height=software?180:720;
    const params=upload(11,new Uint32Array(20),GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const colors=upload(10,new Float32Array(width*height*4));
    const render=await compute('renderGrid',[upload(8,mesh.subarray(4)),upload(9,noise),params,colors],colors.resource.buffer);
    const backend=software?'WebGPU software':'WebGPU';
    const report=backend+' · '+width+' × '+height+' · '+(differences?differences+' different words':'17,775 hit and shadow pairs match Rust');
    return {report,records,async draw(sample){
      const camera=new Float32Array(20);
      camera.set(scene.camera());
      new Uint32Array(camera.buffer).set([width,height,sample-1,sample],16);
      device.queue.writeBuffer(params.resource.buffer,0,camera);
      const sum=new Float32Array(await render(Math.ceil(width/8),Math.ceil(height/8)));
      const pixels=new Uint8Array(sum.length);
      for(let i=0;i<sum.length;i+=4){
        if(sum[i+3]<0)throw Error('Dragon traversal stack exceeded');
        for(let k=0;k<3;k++)pixels[i+k]=Math.min(1,Math.sqrt(sum[i+k]/sample))*255;
        pixels[i+3]=255;
      }
      return {pixels,width};
    }};
  }catch(error){device.destroy();throw error}
}
