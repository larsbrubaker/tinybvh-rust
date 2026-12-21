const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const cp=require('node:child_process');
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM,
    args:process.env.METAL?['--enable-unsafe-webgpu','--use-angle=metal']:process.env.SOFTWARE?['--enable-unsafe-webgpu','--use-angle=swiftshader']:[]});
  try{
    const page=await browser.newPage();
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>console.log(m.text()));
    await page.goto(process.argv[2]||'http://127.0.0.1:8743/');
    await page.waitForSelector('#status[hidden]',{state:'attached'});
    const exe=process.cwd()+'/target/batch-'+process.pid;
    fs.mkdirSync('target',{recursive:true});
    const references={};
    try{
      for(const transformed of [false,true]){
        cp.execFileSync(process.env.CXX||'c++',['-std=c++17','-O2','-pthread','-ffp-contract=off',
          ...(transformed?['-DCWBVH_COMPRESSED_TRIS']:[]),'-Icpp-reference','tests/gpu.cpp','-o',exe]);
        if(!transformed)references.minimal_gpu=references.minimal_amd=cp.execFileSync(exe,['batch']);
        references[transformed?'cw_transform':'cw_edges']=cp.execFileSync(exe,['cw']);
      }
    }finally{fs.rmSync(exe,{force:true})}
    assert.ok(!references.cw_transform.equals(references.cw_edges));
    for(const [id,reference] of Object.entries(references)){
      const cw=id.startsWith('cw_'),stride=cw?20:16;
      assert.equal(reference.length,1024*stride);
      await page.selectOption('#model',id);
      await page.waitForSelector('#export:visible');
      const label=await page.locator('#sample').textContent();
      const details=await page.locator('#report').textContent();
      console.log(label,details);
      const download=page.waitForEvent('download');
      await page.click('#export');
      const csv=fs.readFileSync(await (await download).path(),'utf8').trimEnd().split('\n');
      assert.equal(csv.length,1025);
      const actual=Buffer.alloc(1024*stride);
      for(let i=0;i<1024;i++){
        const [index,hit,face,t,u,v,exact,occluded,limit,shadowMatch]=csv[i+1].split(',');
        assert.equal(+index,i);
        assert.equal(exact,'true',id+' ray '+i);
        assert.equal(hit,String(+t<Math.fround(1e30)));
        for(const [k,value] of [t,u,v].entries())actual.writeFloatLE(+value,i*stride+k*4);
        actual.writeUInt32LE(+face,i*stride+12);
        if(cw){
          assert.equal(shadowMatch,'true',id+' shadow '+i);
          assert.equal(+limit,0.5+(i%32)/64);
          assert.ok(['true','false'].includes(occluded));
          actual.writeUInt32LE(Number(occluded==='true'),i*stride+16);
        }
      }
      if(cw){
        const hitCount=csv.slice(1).filter(line=>line.split(',')[1]==='true').length;
        assert.equal(hitCount,817);
        assert.equal(csv.slice(1).filter(line=>line.split(',')[7]==='true').length,662);
        assert.ok(details.includes(id==='cw_edges'?'CWBVH HQ edges':'CWBVH HQ transforms'));
      }
      assert.ok(actual.equals(reference),id+' browser batch differs from C++');
      console.log(id,actual.length,'bytes match C++');
      if(process.env.METAL)assert.match(label,/^WebGPU ·/);
      if(process.env.REQUIRE_GPU)assert.match(label,/^WebGPU/);
      if(label.startsWith('WebGPU'))assert.match(details,/^1024 matching hit IDs/);
      else assert.ok(details.startsWith('WebGPU unavailable'));
      if(id==='minimal_amd')assert.ok(details.includes('AMD BOX32'));
      await page.selectOption('#model','minimal');
      await page.waitForSelector('#export[hidden]',{state:'attached'});
      await page.waitForSelector('#status[hidden]',{state:'attached'});
    }
    assert.deepEqual(errors,[]);
  }finally{await browser.close()}
})();
