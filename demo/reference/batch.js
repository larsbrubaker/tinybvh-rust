// Transport only. The Rust worker builds both buffers and an independent
// host result. Compare raw hit words before formatting anything for display.
async function dispatch(adapter,batch,rays,amd,stride){
  const device=await adapter.requestDevice();
  try{
    const response=await fetch('./batch.wgsl');
    if(!response.ok)throw Error('Shader download failed');
    const module=device.createShaderModule({code:await response.text()});
    const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');
    if(errors.length)throw Error(errors.map(m=>'Line '+m.lineNum+' · '+m.message).join('\n'));
    const pipeline=await device.createComputePipelineAsync({
      layout:'auto',compute:{module,entryPoint:stride?'batch_wide':amd?'batch_box32':'batch_nearest',constants:stride?{stride}:{}}
    });
    const upload=bytes=>{
      const buffer=device.createBuffer({size:bytes.byteLength,
        usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
      device.queue.writeBuffer(buffer,0,bytes);
      return buffer;
    };
    const buffers=amd?[[3,amd],[2,rays]]:[[stride?4:0,batch.nodes()],[stride?5:1,batch.vertices()],[2,rays]];
    const entries=buffers.map(([binding,data])=>({binding,resource:{buffer:upload(data)}}));
    const output=entries.at(-1).resource.buffer;
    const result=device.createBuffer({size:rays.byteLength,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    const encoder=device.createCommandEncoder();
    const pass=encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
      entries}));
    pass.dispatchWorkgroups(Math.ceil(rays.length/(16*64)));
    pass.end();
    encoder.copyBufferToBuffer(output,0,result,0,rays.byteLength);
    device.queue.submit([encoder.finish()]);
    await result.mapAsync(GPUMapMode.READ);
    const data=new Uint32Array(result.getMappedRange().slice(0));
    result.unmap();
    return data;
  }finally{device.destroy()}
}

export async function runBatch(batch,amd,stride){
  try{
    const reference=batch.reference();
    let data=reference, label='CPU fallback', details='WebGPU unavailable';
    try{
      const adapter=await navigator.gpu?.requestAdapter();
      if(adapter){
        data=await dispatch(adapter,batch,batch.input(),amd,stride);
        label=adapter.info?.isFallbackAdapter?'WebGPU software':'WebGPU';
        if(data.some((v,j)=>j%16===12&&v===0xbf800000))throw Error('Shader stack exceeded');
      }
    }catch(error){
      console.error(error);
      data=reference;label='CPU fallback';details=String(error);
    }
    const values=new Float32Array(data.buffer);
    const expected=new Float32Array(reference.buffer);
    const far=Math.fround(1e30);
    let hits=0,exact=0,sameFace=0,shadows=0,blocked=0;
    let csv='ray,hit,primitive,t,u,v,exact_match'+(stride?',occluded,shadow_limit,shadow_match':'')+'\n';
    for(let i=0;i<1024;i++){
      const j=i*16+12,hit=values[j]<far;
      if(hit)hits++;
      const match=data.subarray(j,j+4).every((v,k)=>v===reference[j+k]);
      if(match)exact++;
      if(data[j+3]===reference[j+3]&&hit===(expected[j]<far))sameFace++;
      const row=[i,hit,hit?data[j+3]:'',...values.subarray(j,j+3),match];
      if(stride){
        const k=j+1024*16,shadowMatch=data[k]===reference[k];
        if(shadowMatch)shadows++;
        if(values[k]===1)blocked++;
        row.push(values[k]===1,0.5+(i%32)/64,shadowMatch);
      }
      csv+=row.map(value=>Object.is(value,-0)?'-0':value).join(',')+'\n';
    }
    if(data!==reference)details=sameFace+' matching hit IDs · '+exact+' bit-identical records out of 1,024';
    if(stride){
      details+=' · CWBVH HQ '+(stride===4?'transforms':'edges')+' · '+blocked+' blocked shadows';
      if(data!==reference)details+=' · '+shadows+' of 1,024 shadow flags match';
      details+='. The interactive view uses the binary CPU tree.';
    }
    if(amd)details+=' · AMD BOX32 layout · '+amd.byteLength.toLocaleString()+' bytes · portable traversal';
    return {sample:label+' · '+hits+' hits in 1,024 rays',details,csv};
  }finally{batch.free()}
}
