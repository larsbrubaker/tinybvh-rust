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
    await page.selectOption('#model','gpu2');
    await wait();
    const report=await page.textContent('#report');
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
