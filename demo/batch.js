// Transport only. The Rust worker builds both buffers and an independent
// host result. Compare raw hit words before formatting anything for display.
async function dispatch(adapter,batch,rays,amd){
  const device=await adapter.requestDevice();
  try{
    const response=await fetch('./batch.wgsl');
    if(!response.ok)throw Error('Shader download failed');
    const module=device.createShaderModule({code:await response.text()});
    const pipeline=await device.createComputePipelineAsync({
      layout:'auto',compute:{module,entryPoint:amd?'batch_box32':'batch_nearest'}
    });
    const upload=bytes=>{
      const buffer=device.createBuffer({size:bytes.byteLength,
        usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
      device.queue.writeBuffer(buffer,0,bytes);
      return buffer;
    };
    const buffers=amd?[[3,amd],[2,rays]]:[[0,batch.nodes()],[1,batch.vertices()],[2,rays]];
    const entries=buffers.map(([binding,data])=>({binding,resource:{buffer:upload(data)}}));
    const output=entries.at(-1).resource.buffer;
    const result=device.createBuffer({size:rays.byteLength,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    const encoder=device.createCommandEncoder();
    const pass=encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
      entries}));
    pass.dispatchWorkgroups(16);
    pass.end();
    encoder.copyBufferToBuffer(output,0,result,0,rays.byteLength);
    device.queue.submit([encoder.finish()]);
    await result.mapAsync(GPUMapMode.READ);
    const data=new Uint32Array(result.getMappedRange().slice(0));
    result.unmap();
    return data;
  }finally{device.destroy()}
}

export async function runBatch(batch,amd){
  try{
    const reference=batch.reference();
    let data=reference, label='CPU fallback', details='WebGPU unavailable';
    try{
      const adapter=await navigator.gpu?.requestAdapter();
      if(adapter){
        data=await dispatch(adapter,batch,batch.input(),amd);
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
    let hits=0,exact=0,sameFace=0;
    let csv='ray,hit,primitive,t,u,v,exact_match\n';
    for(let i=0;i<1024;i++){
      const j=i*16+12,hit=values[j]<far;
      if(hit)hits++;
      const match=data.subarray(j,j+4).every((v,k)=>v===reference[j+k]);
      if(match)exact++;
      if(data[j+3]===reference[j+3]&&hit===(expected[j]<far))sameFace++;
      csv+=[i,hit,hit?data[j+3]:'',...values.subarray(j,j+3),match].join(',')+'\n';
    }
    if(data!==reference)details=sameFace+' matching hit IDs · '+exact+' bit-identical records out of 1,024';
    if(amd)details+=' · AMD BOX32 layout · '+amd.byteLength.toLocaleString()+' bytes · portable traversal';
    return {sample:label+' · '+hits+' hits in 1,024 rays',details,csv};
  }finally{batch.free()}
}
