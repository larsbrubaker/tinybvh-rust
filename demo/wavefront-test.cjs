// Compare four visible samples with the upstream host and kernels.
// Run from the repository root with the local demo server running.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const cp=require('node:child_process');
const path=require('node:path');
(async()=>{
  const file=path.resolve('target/sponza-'+process.pid+'.rgba');
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM});
  try{
    cp.execFileSync('cargo',['test','--release','--test','gpu_example'],{
      stdio:'inherit',env:{...process.env,TINYBVH_SPONZA_RGBA:file}
    });
    const expected=fs.readFileSync(file);
    const page=await browser.newPage();
    page.setDefaultTimeout(120000);
    const errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.route('https://raw.githubusercontent.com/jbikker/tinybvh/*/testdata/*',route=>{
      const name=new URL(route.request().url()).pathname.split('/').pop();
      return route.fulfill({path:'cpp-reference/testdata/'+name,headers:{'access-control-allow-origin':'*'}});
    });
    const url=new URL(process.argv[2]||'http://127.0.0.1:8743/');
    url.searchParams.set('model','wavefront');
    await page.goto(url.href);
    const wait=n=>page.waitForFunction(n=>document.querySelector('#status').hidden &&
      Number(document.querySelector('#tick').textContent)===n,n);
    const pixels=async()=>Buffer.from(await page.evaluate(()=>{
      const v=document.querySelector('#view');
      const bytes=v.getContext('2d').getImageData(0,0,v.width,v.height).data;
      let s='';
      for(let i=0;i<bytes.length;i+=16384)s+=String.fromCharCode(...bytes.subarray(i,i+16384));
      return btoa(s);
    }),'base64');
    await wait(1);
    const first=await pixels();
    assert.equal(first.length,1280*720*4);
    assert.equal(expected.length,4*first.length);
    for(let sample=1;sample<=4;sample++){
      if(sample>1){
        await page.click('#step');
        await wait(sample);
      }
      const actual=sample===1?first:await pixels();
      const frame=expected.subarray((sample-1)*first.length,sample*first.length);
      let mismatches=0;
      for(let i=0;i<actual.length;i+=4)if(frame.readUInt32LE(i)!==actual.readUInt32LE(i)){
        if(!mismatches)console.log('First difference at',i/4,frame.subarray(i,i+4),actual.subarray(i,i+4));
        mismatches++;
      }
      assert.equal(mismatches,0,'sample '+sample+' pixel differences');
      console.log('Sponza sample',sample,'matches all 921,600 pixels');
    }
    if(process.env.CAPTURE_SPONZA){
      const png=await page.evaluate(()=>document.querySelector('#view').toDataURL().split(',')[1]);
      fs.writeFileSync(process.env.CAPTURE_SPONZA,Buffer.from(png,'base64'));
    }
    await page.keyboard.press('o');
    await wait(1);
    const moved=await pixels();
    assert.ok(!first.equals(moved));
    await page.reload();
    await wait(1);
    assert.ok(moved.equals(await pixels()));
    await page.click('#reset');
    await page.waitForFunction(()=>document.querySelector('#status').hidden);
    assert.ok(first.equals(await pixels()));
    assert.deepEqual(errors,[]);
    console.log('Sponza · refinement, projection, restore and reset passed');
  }finally{
    if(fs.existsSync(file))fs.unlinkSync(file);
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
