import {pathConstants} from './dragon.js';

// A 12-word record exposes the same intermediate fields as the CL test driver.
export async function hairRenderer(scene,adapter,requestedWidth){
  const captureFields=!!requestedWidth;
  let width=requestedWidth??(adapter&&!adapter.info?.isFallbackAdapter?1280:640);
  let height=width*9/16;
  let trace=()=>scene.trace(width);
  let stride=12;
  let backend='Rust · WebAssembly';
  if(adapter&&(requestedWidth||!adapter.info?.isFallbackAdapter)){
    let device;
    try{
      device=await adapter.requestDevice();
      const sources=await Promise.all(['batch','math','hair'].map(async name=>{
        const response=await fetch(name+'.wgsl');
        if(!response.ok)throw Error('Missing '+name+' shader');
        return response.text();
      }));
      const module=device.createShaderModule({code:sources.join('\n')});
      const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');
      if(errors.length)throw Error(errors.map(m=>'Line '+m.lineNum+' '+m.message).join('\n'));
      const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{
        module,entryPoint:'traceHair',constants:{...pathConstants(adapter),intervalShift:13,captureFields}
      }});
      const storage=GPUBufferUsage.STORAGE;
      const entries=[];
      function buffer(binding,size,usage,input){
        const buffer=device.createBuffer({size,usage:usage|GPUBufferUsage.COPY_DST});
        if(input)device.queue.writeBuffer(buffer,0,input);
        entries.push({binding,resource:{buffer}});
        return buffer;
      }
      const upload=(binding,data)=>buffer(binding,data.byteLength,storage,data);
      upload(0,scene.tree());upload(6,scene.order());upload(7,scene.ranges());
      upload(8,scene.curves());upload(14,scene.reciprocal_table());
      const camera=buffer(9,96,GPUBufferUsage.UNIFORM);
      const size=width*height*(captureFields?48:4);
      const output=buffer(10,size,storage|GPUBufferUsage.COPY_SRC);
      const read=device.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries});
      trace=async()=>{
        const params=new Float32Array(24);
        params.set(scene.camera());
        new Uint32Array(params.buffer).set([width,height],20);
        device.queue.writeBuffer(camera,0,params);
        const encoder=device.createCommandEncoder();
        const pass=encoder.beginComputePass();
        pass.setPipeline(pipeline);pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(Math.ceil(width/8),Math.ceil(height/8));pass.end();
        encoder.copyBufferToBuffer(output,0,read,0,size);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const words=new Uint32Array(read.getMappedRange()).slice();
        read.unmap();
        return words;
      };
      stride=captureFields?12:1;
      backend='WebGPU';
    }catch(e){
      device?.destroy();
      if(requestedWidth)throw e;
      width=640;height=360;
      console.warn('Hair shader unavailable',e);
    }
  }
  async function draw(){
    const words=await trace();
    const pixels=new Uint8Array(width*height*4);
    for(let i=0,j=0;i<words.length;i+=stride,j+=4){
      const c=words[i];
      pixels[j]=c>>16;pixels[j+1]=c>>8;pixels[j+2]=c;pixels[j+3]=255;
    }
    const report=backend+' · '+width+' × '+height+' · '+scene.segments().toLocaleString()+' spline segments';
    return {pixels,width,report};
  }
  return {draw,trace};
}
