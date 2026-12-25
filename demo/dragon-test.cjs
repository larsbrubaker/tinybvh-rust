// Read the real worker transfer and compare all hit and shadow fields to C++.
const {chromium}=require('playwright');
const fs=require('node:fs');
const cp=require('node:child_process');
const assert=require('node:assert/strict');
(async()=>{
  const args=process.env.METAL?['--enable-unsafe-webgpu','--use-angle=metal']:
    process.env.SOFTWARE?['--enable-unsafe-webgpu','--use-angle=swiftshader']:[];
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM,args});
  try{
    const page=await browser.newPage();
    await require('./pinned-assets.cjs')(page);
    page.setDefaultTimeout(180000);
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>console.log(m.text().slice(0,300)));
    await page.addInitScript(()=>{
      window.Worker=class extends Worker{
        constructor(...args){
          super(...args);
          this.addEventListener('message',({data})=>{
            if(data.progress)console.log(data.progress);
            if(data.error)window.failure=data.error;
            if(data.records){
              const bytes=new Uint8Array(data.records.buffer);
              let text='';
              for(let i=0;i<bytes.length;i+=16384)text+=String.fromCharCode(...bytes.subarray(i,i+16384));
              window.records=btoa(text);
            }
          });
        }
      };
    });
    await page.goto(process.argv[2]||'http://127.0.0.1:8743/');
    const wait=async()=>{
      await page.waitForFunction(()=>window.failure||document.querySelector('#status').hidden);
      const error=await page.evaluate(()=>window.failure);
      if(error)throw Error(error);
    };
    await wait();
    // Compare each side of all 256 RGB thresholds over eight sample counts.
    const pixels=await page.evaluate(async()=>{
      const {dragon_pixels}=await import('./pkg/tinybvh_demo.js');
      const result=[];
      for(const samples of [1,2,3,5,7,31,257,4095]){
        const sum=new Float32Array(256*4),bits=new Uint32Array(sum.buffer);
        for(let i=0;i<256;i++){
          const v=Math.fround(i/255),j=4*i;
          sum[j+1]=Math.fround(v*v)*samples;
          bits[j]=Math.max(0,bits[j+1]-1);
          bits[j+2]=bits[j+1]+1;
        }
        const rgba=dragon_pixels(sum,samples);
        for(let i=0;i<rgba.length;i+=4)result.push(rgba[i+2],rgba[i+1],rgba[i],0);
      }
      return result;
    });
    const capture=fs.readFileSync('tests/data/gpu2-m5-finalize.bin');
    assert.ok(capture.equals(Buffer.from(pixels)),'Wasm colors differ from OpenCL');
    console.log('All 2,048 Finalize pixels match Apple M5 OpenCL');
    const start=Date.now();
    await page.selectOption('#model','gpu2');
    await wait();
    const report=await page.textContent('#report');
    console.log("First frame after selection (ms)",Date.now()-start);
    console.log(report);
    assert.equal(await page.textContent('#faces'),'3,375');
    assert.equal(await page.textContent('#nodes'),'3,374');
    const frame=()=>page.locator('#view').evaluate(c=>c.toDataURL());
    const first=await frame();
    if(process.env.METAL)fs.writeFileSync("target/dragon.png",Buffer.from(first.split(",")[1],"base64"));
    assert.ok(await page.locator("#view").evaluate(c=>{const p=c.getContext("2d").getImageData(0,0,c.width,c.height).data;return new Set(p).size>24}),"expected a shaded frame");
    if(process.env.METAL||process.env.SOFTWARE){
      assert.match(report,process.env.METAL?/^WebGPU · 1280/:/^WebGPU software/);
      const actual=Buffer.from(await page.evaluate(()=>window.records),'base64');
      const exe=process.cwd()+'/target/dragon-web-'+process.pid;
      fs.mkdirSync('target',{recursive:true});
      cp.execFileSync('python3',['tests/dragon.py',exe]);
      let expected;
      try{expected=cp.execFileSync(exe,['rays'],{cwd:'cpp-reference'});}finally{fs.unlinkSync(exe)}
      assert.equal(actual.length,17775*20);
      const i=actual.findIndex((v,j)=>v!==expected[j]);
      if(i!==-1)console.log('first difference',Math.floor(i/20),actual.subarray(i-i%20,i-i%20+20),expected.subarray(i-i%20,i-i%20+20));
      assert.equal(i,-1);
      assert.equal(actual.length,expected.length);
      console.log('All',actual.length,'bytes match C++');
      await page.click('#step');
      await wait();
      assert.equal(await page.textContent('#tick'),'2');
      assert.ok(first!==await frame());
    }
    await page.keyboard.press('ArrowRight');
    await wait();
    assert.ok(first!==await frame());
    await page.click('#reset');
    await wait();
    assert.equal(await page.textContent('#tick'),'1');
    assert.ok(first===await frame(),'reset should reproduce the first sample');
    assert.deepEqual(errors,[]);
  }finally{await browser.close()}
})()
