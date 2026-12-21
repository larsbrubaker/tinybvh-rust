// The two path-tracer passes use the full upstream scene and frame seeds.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const cp=require('node:child_process');

(async()=>{
 const exe=process.cwd()+'/target/pt-web-'+process.pid;
 cp.execFileSync(process.env.CXX||'c++',['-std=c++17','-O2','-ffp-contract=off','-Icpp-reference','-pthread','-DPATH_TRACER','tests/custom.cpp','-o',exe]);
 const info=cp.execFileSync(exe,[exe+'.raw'],{cwd:'cpp-reference',encoding:'utf8'});
 const expected=fs.readFileSync(exe+'.raw');
 fs.unlinkSync(exe);
 fs.unlinkSync(exe+'.raw');
 const n=800*600*4;
 assert.equal(expected.length,2*n);
 for(let i=0;i<expected.length;i+=4){[expected[i],expected[i+2]]=[expected[i+2],expected[i]];expected[i+3]=255}
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM});
 try{
   const page=await browser.newPage();
   page.on('pageerror',console.error);
   page.on('requestfailed',r=>console.error(r.url(),r.failure()));
   page.on('response',r=>{if(!r.ok())console.error(r.url(),r.status())});
   const url=new URL(process.argv[2]||'http://127.0.0.1:8743/');
   if(info.includes('reversed=1'))url.searchParams.set('rng','reverse');
   await page.goto(url.href);
   const ready=async()=>{
     await page.waitForFunction(()=>document.querySelector('#status').hidden||/error|unavailable/i.test(document.querySelector('#status').textContent),null,{timeout:180000});
     const status=page.locator('#status');
     assert.ok(await status.isHidden(),await status.textContent());
   };
   const read=async()=>{
     await ready();
     return Buffer.from(await page.locator('#view').evaluate(c=>{
       const bytes=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
       let text='';
       for(let i=0;i<bytes.length;i+=16384)text+=String.fromCharCode(...bytes.subarray(i,i+16384));
       return btoa(text);
     }),'base64');
   };
   await ready();
   await page.selectOption('#model','pt');
   for(let frame=0;frame<2;frame++){
     if(frame)await page.click('#step');
     const actual=await read();
     assert.equal(actual.length,n);
     const diffs=actual.reduce((count,x,i)=>count+(x!==expected[frame*n+i]),0);
     const first=actual.findIndex((x,i)=>x!==expected[frame*n+i]);
     console.log('Sample',frame+1,'differing bytes',diffs,'first difference',first);
     assert.equal(diffs,0);
     assert.equal(await page.locator('#tick').textContent(),String(frame+1));
   }
   await page.keyboard.press('ArrowRight');
   const rotated=await read();
   assert.ok(!rotated.equals(expected.subarray(0,n)));
   assert.equal(await page.locator('#tick').textContent(),'1');
   await page.click('#play');
   await page.waitForFunction(()=>Number(document.querySelector('#tick').textContent)>1,null,{timeout:60000});
   await page.reload();
   await page.waitForFunction(()=>document.querySelector('#model').value==='pt');
   assert.ok((await read()).equals(rotated),'Refresh must restore the rotated first pass');
   assert.equal(await page.locator('#tick').textContent(),'1');
   assert.equal(await page.locator('#play').textContent(),'Refine');
   console.log('Refresh restored the rotated view paused at one sample');
   await page.click('#reset');
   assert.ok((await read()).equals(expected.subarray(0,n)));
   console.log('Camera change restarted accumulation and reset matched C++');
 }finally{await browser.close()}
})();
