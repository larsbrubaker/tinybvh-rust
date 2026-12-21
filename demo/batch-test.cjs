const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const cp=require('node:child_process');
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM,
    args:process.env.SOFTWARE?['--enable-unsafe-webgpu','--use-angle=swiftshader']:[]});
  try{
    const page=await browser.newPage();
    page.on('pageerror',console.error);
    page.on('console',m=>console.log(m.text()));
    await page.goto(process.argv[2]||'http://127.0.0.1:8743/');
    await page.waitForSelector('#status[hidden]',{state:'attached'});
    const exe=process.cwd()+'/target/batch-'+process.pid;
    fs.mkdirSync('target',{recursive:true});
    cp.execFileSync(process.env.CXX||'c++',['-std=c++17','-O2','-pthread','-ffp-contract=off','-Icpp-reference','tests/gpu.cpp','-o',exe]);
    const reference=cp.execFileSync(exe,['batch']);
    fs.unlinkSync(exe);
    for(const id of ['minimal_gpu','minimal_amd']){
      await page.selectOption('#model',id);
      await page.waitForSelector('#export:visible');
      const label=await page.locator('#sample').textContent();
      const details=await page.locator('#report').textContent();
      console.log(label,details);
      const download=page.waitForEvent('download');
      await page.click('#export');
      const csv=fs.readFileSync(await (await download).path(),'utf8').trimEnd().split('\n');
      assert.equal(csv.length,1025);
      const actual=Buffer.alloc(1024*16);
      for(let i=0;i<1024;i++){
        const [index,hit,face,t,u,v,exact]=csv[i+1].split(',');
        assert.equal(+index,i);
        assert.equal(exact,'true');
        assert.equal(hit,String(+t<Math.fround(1e30)));
        for(const [k,value] of [t,u,v].entries())actual.writeFloatLE(+value,i*16+k*4);
        actual.writeUInt32LE(+face,i*16+12);
      }
      assert.ok(actual.equals(reference),'browser batch differs from C++');
      console.log('All 16,384 hit bytes match C++ BVH_GPU::Intersect');
      if(process.env.REQUIRE_GPU)assert.match(label,/^WebGPU/);
      if(label.startsWith('WebGPU'))assert.match(details,/^1024 matching hit IDs/);
      else assert.ok(details.startsWith('WebGPU unavailable'));
      if(id==='minimal_amd')assert.ok(details.includes('AMD BOX32'));
      await page.selectOption('#model','minimal');
      await page.waitForSelector('#export[hidden]',{state:'attached'});
      await page.waitForSelector('#status[hidden]',{state:'attached'});
    }
  }finally{await browser.close()}
})();
