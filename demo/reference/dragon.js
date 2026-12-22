import {dragon_pixels} from './pkg/tinybvh_demo.js';
export const pathConstants=adapter=>({portableFma:adapter.info?.vendor!=='apple'});
export async function normalizationBuffer(device,adapter){
  let data=new Uint32Array(1);
  if(adapter.info?.vendor!=='apple'){
    const response=await fetch('m5-math.bin');
    if(!response.ok)throw Error('Missing M5 math tables');
    data=new Uint32Array(await response.arrayBuffer());
    if(data.length!==21824+9887)throw Error('Invalid M5 math tables');
  }
  const buffer=device.createBuffer({size:data.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
  device.queue.writeBuffer(buffer,0,data);
  return {binding:14,resource:{buffer}};
}
// The Rust worker owns the scene. Retain GPU buffers across progressive samples.
export async function dragonRenderer(scene,mesh,noise,adapter,resolution){
  const device=await adapter.requestDevice();
  try{
    const sources=await Promise.all(['batch','math','dragon'].map(async name=>{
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
    const pipeline=(entryPoint,constants={})=>device.createComputePipelineAsync({
      layout:'auto',compute:{module,entryPoint,constants:{...pathConstants(adapter),...constants}}});
    function stage(pipe,entries){
      const group=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries});
      return (pass,x,y=1)=>{
        pass.setPipeline(pipe);pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(x,y);
      };
    }
    function readback(output){
      const read=device.createBuffer({size:output.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      return async encoder=>{
        encoder.copyBufferToBuffer(output,0,read,0,output.size);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const bytes=read.getMappedRange().slice(0);
        read.unmap();
        return bytes;
      };
    }
    const probes=upload(2,scene.probes()),out=probes.resource.buffer;
    const check=stage(await pipeline('checkGrid'),[...common,probes]);
    const encoder=device.createCommandEncoder();
    const pass=encoder.beginComputePass();
    check(pass,Math.ceil(out.size/(64*64)));
    pass.end();
    const data=new Uint32Array(await readback(out)(encoder));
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
    const [width,height]=resolution??(software?[320,180]:[1280,720]);
    const [generate,extend,shade,connect]=await Promise.all([
      pipeline('generatePaths'),pipeline('extendPaths',{openCl:1}),
      pipeline('shadePaths'),pipeline('connectPaths',{openCl:1})]);
    // Allocate paths and shadows for 64 rows, about 16 MiB at 1280 pixels.
    const rows=Math.min(64,height);
    const scratch=(binding,size)=>({binding,resource:{buffer:device.createBuffer({size,usage:storage})}});
    const paths=scratch(12,width*rows*64);
    const shadows=scratch(13,width*rows*3*48);
    const colors=scratch(10,width*height*16);
    const pixelsFrom=readback(colors.resource.buffer);
    const geometry=upload(8,mesh.subarray(4)),blue=upload(9,noise);
    const model=await normalizationBuffer(device,adapter);
    const strips=[];
    for(let row=0;row<height;row+=rows){
      const params=upload(11,new Uint32Array(20),GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
      const start=stage(generate,[params,paths,model]);
      const trace=stage(extend,[...common,params,paths]);
      const light=stage(shade,[common[4],geometry,blue,colors,params,paths,shadows,model]);
      const finish=stage(connect,[...common,colors,params,shadows]);
      const gx=Math.ceil(width/8),gy=Math.ceil(Math.min(rows,height-row)/8);
      strips.push((encoder,camera)=>{
        new Uint32Array(camera.buffer)[19]=row;
        device.queue.writeBuffer(params.resource.buffer,0,camera);
        encoder.clearBuffer(shadows.resource.buffer);
        const pass=encoder.beginComputePass();
        start(pass,gx,gy);
        for(let depth=0;depth<3;depth++){
          trace(pass,gx,gy);
          light(pass,gx,gy);
        }
        finish(pass,gx,gy);
        pass.end();
      });
    }
    const backend=software?'WebGPU software':'WebGPU';
    const report=backend+' · '+width+' × '+height+' · '+(differences?differences+' different words':'17,775 hit and shadow pairs match Rust');
    return {report,records,async draw(sample){
      const camera=new Float32Array(20);
      camera.set(scene.camera());
      new Uint32Array(camera.buffer).set([width,height,sample-1],16);
      const encoder=device.createCommandEncoder();
      if(sample===1)encoder.clearBuffer(colors.resource.buffer);
      for(const draw of strips)draw(encoder,camera);
      const sum=new Float32Array(await pixelsFrom(encoder));
      return {pixels:dragon_pixels(sum,sample),width};
    }};
  }catch(error){device.destroy();throw error}
}
