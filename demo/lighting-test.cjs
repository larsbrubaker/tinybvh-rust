// Exercise the production browser path tracer against the upstream wavefront kernels.
const {chromium}=require('playwright');
const fs=require('node:fs');
const cp=require('node:child_process');
const assert=require('node:assert/strict');

(async()=>{
  const full=!!process.env.OPENCL;
  const width=full?1280:64,height=full?720:36;
  let expected;
  if(full){
    const exe=process.cwd()+'/target/lighting-'+process.pid;
    fs.mkdirSync('target',{recursive:true});
    cp.execFileSync('python3',['tests/dragon.py',exe,'--opencl']);
    try{expected=cp.execFileSync(exe,['extend-render-full'],{cwd:'cpp-reference',maxBuffer:32*1024*1024})}
    finally{fs.unlinkSync(exe)}
  }else expected=fs.readFileSync('tests/data/gpu2-m5-lighting.bin');
  const size=width*height*4;
  assert.equal(expected.length,5*size);
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM,
    args:['--enable-unsafe-webgpu',process.env.SOFTWARE?'--use-angle=swiftshader':'--use-angle=metal']});
  try{
    const page=await browser.newPage();
    await require('./pinned-assets.cjs')(page);
    await page.goto(process.argv[2]||'http://127.0.0.1:8743/');
    let offset=0;
    const diffs=Array(5).fill(0);
    await page.exposeFunction('compareFrame',text=>{
      const bytes=Buffer.from(text,'base64');
      for(let j=0;j<bytes.length;j+=4){
        const i=offset+j,frame=Math.floor(i/size);
        const rgb=(bytes[j]<<16)|(bytes[j+1]<<8)|bytes[j+2];
        if(rgb!==expected.readUInt32LE(i)){
          if(diffs[frame]++<2)console.log(frame+1,(i%size)/4,rgb.toString(16),expected.readUInt32LE(i).toString(16));
        }
      }
      offset+=bytes.length;
    });
    if(full&&!process.env.SOFTWARE){
      // Read the visible canvas, including sample advancement through the UI.
      page.setDefaultTimeout(180000);
      const wait=()=>page.waitForFunction(()=>document.querySelector('#status').hidden);
      await wait();
      await page.selectOption('#model','gpu2');
      for(let i=1;i<=5;i++){
        if(i>1)await page.click('#step');
        await wait();
        assert.equal(await page.textContent('#tick'),String(i));
        await page.locator('#view').evaluate(async c=>{
          const rgba=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
          const pixels=new Uint8Array(rgba.buffer);
          for(let j=0;j<pixels.length;j+=1048576)await window.compareFrame(pixels.subarray(j,j+1048576).toBase64());
        });
        assert.equal(offset,i*size);
      }
    }else assert.equal(await page.evaluate(async resolution=>{
      const {dragonRenderer}=await import('./dragon.js');
      const {Dragons,default:init}=await import('./pkg/tinybvh_demo.js');
      await init();
      const read=async name=>{
        const response=await fetch('https://raw.githubusercontent.com/jbikker/tinybvh/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/testdata/'+name);
        if(!response.ok)throw Error('Failed to load '+name);
        return new Uint8Array(await response.arrayBuffer());
      };
      const [mesh,noise]=await Promise.all([read('dragon.bin'),read('blue_noise_128x128x8_2d.raw')]);
      const scene=new Dragons(mesh);
      const adapter=await navigator.gpu.requestAdapter();
      const view=await dragonRenderer(scene,mesh,noise,adapter,resolution);
      for(let i=1;i<=5;i++){
        const {pixels}=await view.draw(i);
        for(let j=0;j<pixels.length;j+=1048576)await window.compareFrame(pixels.subarray(j,j+1048576).toBase64());
      }
      scene.free();
      return !!adapter.info?.isFallbackAdapter;
    },[width,height]),!!process.env.SOFTWARE);
    console.log(width,height,'different pixels per sample',diffs);
    assert.equal(offset,expected.length);
    assert.deepEqual(diffs,[0,0,0,0,0]);
  }finally{await browser.close()}
})();
