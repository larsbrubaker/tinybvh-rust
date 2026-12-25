// Compare the exact same primary-ray function used by the renderer to
// wavefront2.cl Generate. Set OPENCL=1 for both original-size image buffers.
const fs=require('node:fs');
const cp=require('node:child_process');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');

function reference(full,extend){
  if(!full){
    const data=fs.readFileSync('tests/data/gpu2-m5-generate.bin');
    if(extend){
      const hits=fs.readFileSync('tests/data/gpu2-m5-extend.bin');
      assert.equal(hits.length*4,data.length);
      for(let i=0;i<hits.length;i+=16)hits.copy(data,i*4+48,i,i+16);
    }
    return data;
  }
  const exe=process.cwd()+'/target/generate-'+process.pid;
  fs.mkdirSync('target',{recursive:true});
  cp.execFileSync('python3',['tests/dragon.py',exe,'--opencl']);
  try{
    return cp.execFileSync(exe,[extend?'extend-full':'full'],{cwd:'cpp-reference',maxBuffer:128*1024*1024});
  }finally{fs.unlinkSync(exe)}
}
(async()=>{
  const full=!!process.env.OPENCL;
  const width=full?1280:64,height=full?720:36;
  const extend=!!process.env.EXTEND;
  const expected=reference(full,extend);
  assert.equal(expected.length,2*width*height*64);
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM,
    args:['--enable-unsafe-webgpu',process.env.SOFTWARE?'--use-angle=swiftshader':'--use-angle=metal']});
  try{
    const page=await browser.newPage();
    await require('./pinned-assets.cjs')(page);
    await page.goto(process.argv[2]||'http://127.0.0.1:8743/');
    let offset=0;
    const diffs=Array(16).fill(0);
    await page.exposeFunction('comparePaths',text=>{
      const actual=Buffer.from(text,'base64');
      const original=expected.subarray(offset,offset+actual.length);
      assert.equal(actual.length,original.length);
      if(!original.equals(actual)){
        for(let i=0;i<actual.length;i+=4){
          if(actual.readUInt32LE(i)!==original.readUInt32LE(i))diffs[((i+offset)>>2)&15]++;
        }
      }
      offset+=actual.length;
    });
    const software=await page.evaluate(async({width,height,extend})=>{
      const adapter=await navigator.gpu.requestAdapter();
      const device=await adapter.requestDevice();
      try{
        const code=(await Promise.all(['batch','math','dragon'].map(async name=>(await fetch(name+'.wgsl')).text()))).join('\n');
        const {normalizationBuffer,pathConstants}=await import('./dragon.js');
        const constants=pathConstants(adapter);
        const module=device.createShaderModule({code});
        const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'generatePaths',constants}});
        const params=device.createBuffer({size:80,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
        const size=width*height*64;
        const out=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
        const read=device.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const model=await normalizationBuffer(device,adapter);
        const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
          {binding:11,resource:{buffer:params}},{binding:12,resource:{buffer:out}},model]});
        let trace,sceneGroup;
        if(extend){
          const {Dragons,default:init}=await import('./pkg/tinybvh_demo.js');
          await init();
          const response=await fetch('https://raw.githubusercontent.com/jbikker/tinybvh/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/testdata/dragon.bin');
          if(!response.ok)throw Error('Failed to download dragon');
          const scene=new Dragons(new Uint8Array(await response.arrayBuffer()));
          trace=await device.createComputePipelineAsync({layout:'auto',
            compute:{module,entryPoint:'extendPaths',constants:{...constants,openCl:1,stride:3}}});
          function upload(binding,data){
            const buffer=device.createBuffer({size:data.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
            device.queue.writeBuffer(buffer,0,data);
            return {binding,resource:{buffer}};
          }
          sceneGroup=device.createBindGroup({layout:trace.getBindGroupLayout(0),entries:[
            upload(0,scene.top()),upload(4,scene.wide()),upload(5,scene.triangles()),
            upload(6,scene.indices()),upload(7,scene.placements()),
            {binding:11,resource:{buffer:params}},{binding:12,resource:{buffer:out}}]});
          scene.free();
        }
        for(const i of [0,1]){
          const f=new Float32Array(20);
          f.set(i?[7,7,-8,0,0,0,1,0,1,0,0,0,0,.8,0,0]:[0,30,0,0,-1,0,0,0,0,0,1,0,0,.8,0,0]);
          new Uint32Array(f.buffer).set([width,height,i*4,0],16);
          device.queue.writeBuffer(params,0,f);
          const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
          pass.setPipeline(pipeline);pass.setBindGroup(0,group);
          pass.dispatchWorkgroups(width/8,Math.ceil(height/8));pass.end();
          if(extend){
            const step=enc.beginComputePass();
            step.setPipeline(trace);step.setBindGroup(0,sceneGroup);
            step.dispatchWorkgroups(width/8,Math.ceil(height/8));step.end();
          }
          enc.copyBufferToBuffer(out,0,read,0,size);device.queue.submit([enc.finish()]);
          await read.mapAsync(GPUMapMode.READ);
          const bytes=new Uint8Array(read.getMappedRange());
          for(let j=0;j<size;j+=1024*1024)await window.comparePaths(bytes.subarray(j,j+1024*1024).toBase64());
          read.unmap();
        }
        return !!adapter.info?.isFallbackAdapter;
      }finally{device.destroy()}
    },{width,height,extend});
    assert.equal(software,!!process.env.SOFTWARE);
    assert.equal(offset,expected.length);
    console.log(width,height,'differing words by PathState field',diffs);
    assert.deepEqual(diffs,Array(16).fill(0));
    console.log(offset,extend?'Extend':'Generate','bytes match Apple M5 OpenCL');
  }finally{await browser.close()}
})();
