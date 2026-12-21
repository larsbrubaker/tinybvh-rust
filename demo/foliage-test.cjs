const {chromium}=require('playwright');
const fs=require('node:fs');
const cp=require('node:child_process');
const assert=require('node:assert/strict');
const root=process.argv[2]||'http://127.0.0.1:8743/';
const dir=process.env.REFERENCE||'target/foliage-browser-'+process.pid;
if(!process.env.REFERENCE)cp.execFileSync('python3',['demo/scene/tests/reference.py',dir]);
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM});
 try{
  const page=await browser.newPage();
  page.setDefaultTimeout(180000);
  page.on('pageerror',e=>console.error(e.message));
  page.on('console',m=>{if(m.type()==='error')console.log(m.text().slice(0,200))});
  if(!process.env.LIVE)await page.route('https://raw.githubusercontent.com/jbikker/tinybvh/*/testdata/**',route=>{
    const name=new URL(route.request().url()).pathname.split('/testdata/')[1];
    const path='cpp-reference/testdata/'+name;
    return route.fulfill({path,headers:{'Access-Control-Allow-Origin':'*'}});
  });
  await page.addInitScript(()=>{
    window.Worker=class extends Worker{
      constructor(...args){
        super(...args);
        this.addEventListener('message',({data})=>{if(data.error)window.failure=data.error;});
        this.addEventListener('error',e=>window.failure=e.message||'Worker failed');
      }
    };
  });
  const frame=async()=>{
    await page.waitForFunction(()=>window.failure||document.querySelector('#status').hidden);
    const failure=await page.evaluate(()=>window.failure);
    if(failure)throw Error(failure);
    return Buffer.from(await page.locator('#view').evaluate(c=>new Uint8Array(c.getContext('2d').getImageData(0,0,c.width,c.height).data.buffer).toBase64()),'base64');
  };
  const bytes=800*600*4;
  const warm=fs.readFileSync(dir+'/warm.bin'),cold=fs.readFileSync(dir+'/cold.bin');
  let failures=0;
  for(const [model,expected] of [['foliage',warm.subarray(-2*bytes,-bytes)],['foliage_raw',cold.subarray(-bytes)],['foliage_voxel',warm.subarray(-bytes)]]){
    if(model==='foliage')await page.goto(root+'?model='+model);
    else await page.selectOption('#model',model);
    const actual=await frame();
    assert.equal(actual.length,bytes);
    assert.equal(await page.textContent('#faces'),'130,451');
    let diff=0;
    for(let i=0;i<bytes;i+=4){
      if(actual.readUInt32LE(i)!==(expected.readUInt32LE(i)|0xff000000)>>>0){
        if(diff++<5)console.log(i/4,actual.readUInt32LE(i).toString(16),expected.readUInt32LE(i).toString(16));
      }
    }
    console.log(model,diff,'pixels differ');
    console.log(model,'RGBA SHA256',require('node:crypto').createHash('sha256').update(actual).digest('hex'));
    failures+=diff;
    const png=await page.locator('#view').evaluate(c=>c.toDataURL());
    fs.writeFileSync('target/'+model+'.png',Buffer.from(png.split(',')[1],'base64'));
    if(model==='foliage'){
      await page.keyboard.press('ArrowRight');
      const rotated=await frame();
      assert.ok(!rotated.equals(actual));
      await page.reload();
      assert.ok((await frame()).equals(rotated));
      await page.click('#reset');
      assert.ok((await frame()).equals(actual));
      console.log('Rotation, refresh and reset passed');
    }
  }
  assert.equal(failures,0);
 }finally{
  await browser.close();
  if(!process.env.REFERENCE)fs.rmSync(dir,{recursive:true});
 }
})().catch(error=>{console.error(error);process.exitCode=1});
