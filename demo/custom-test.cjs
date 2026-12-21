const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const cp=require('node:child_process');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM});
 try{
 const p=await browser.newPage();
 p.on('pageerror',console.error);
 p.on('console',m=>console.log(m.text()));
 await p.goto(process.argv[2]||'http://127.0.0.1:8743/');
 const ready=()=>p.waitForFunction(()=>document.querySelector('#status').hidden,null,{timeout:45000});
 await ready();
 const ascii='target/ascii-'+process.pid;
 cp.execFileSync(process.env.CXX||'c++',['-std=c++17','-O2','-ffp-contract=off','-pthread','-Icpp-reference','cpp-reference/examples/tiny_bvh_renderer.cpp','-o',ascii]);
 try{
   await p.selectOption('#model','renderer');await ready();
   const text=await p.locator('#ascii').textContent();
   assert.equal(text,cp.execFileSync(ascii,{encoding:'utf8'}));
   console.log('renderer all',text.length,'bytes match');
 }finally{fs.unlinkSync(ascii)}
 const read=()=>p.locator('#view').evaluate(c=>{
   const bytes=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
   let text='';
   for(let i=0;i<bytes.length;i+=16384)text+=String.fromCharCode(...bytes.subarray(i,i+16384));
   return btoa(text);
 });
 for(const id of ['xray','voxel','raybundle','viewer','collide','instancing','instancing_double','custom','custom_double']){
   const exe=process.cwd()+'/target/'+id+'-web-test';
   let expected;
   if(id==='xray'){
     cp.execFileSync(process.env.CXX||'c++',['-std=c++20','-O2','-ffp-contract=off','-Icpp-reference','-pthread','tests/dobb_view.cpp','-o',exe]);
     expected=cp.execFileSync(exe,[],{cwd:'cpp-reference'});
   }else if(id==='voxel'){
     cp.execFileSync(process.env.CXX||'c++',['-std=c++17','-O2','-ffp-contract=off','-Icpp-reference','-pthread','tests/voxel.cpp','-lz','-o',exe]);
     expected=cp.execFileSync(exe,[],{cwd:'cpp-reference',input:Buffer.alloc(0),maxBuffer:2000000});
   }else{
     cp.execFileSync(process.env.CXX||'c++',['-std=c++17','-O2','-ffp-contract=off','-Icpp-reference','-pthread',...(id==='raybundle'?['-DBUNDLE']:[]),...(id==='viewer'?['-DVIEWER','-DWEB_FMA']:[]),...(id==='collide'?['-DCOLLIDE']:[]),...(id.endsWith('_double')?['-DWIDE']:[]),...(id.startsWith('instancing')?['-DINSTANCING']:[]),'tests/custom.cpp','-o',exe]);
     const info=cp.execFileSync(exe,[exe+'.raw'],{cwd:'cpp-reference'});
     if(id==='collide'){
       const url=new URL(p.url());
       url.searchParams.set('fabs',info.toString().includes('fabs-width=8')?'64':'32');
       await p.goto(url.href);await ready();
     }
     expected=fs.readFileSync(exe+'.raw');
     fs.unlinkSync(exe+'.raw');
   }
   fs.unlinkSync(exe);
   for(let i=0;i<expected.length;i+=4){[expected[i],expected[i+2]]=[expected[i+2],expected[i]];expected[i+3]=255}
   await p.selectOption('#model',id);await ready();
   const original=await read();
   assert.ok(expected.equals(Buffer.from(original,'base64')),id+' differs from C++');
   console.log(id,'all',expected.length/4,'pixels match');
   if(id==='collide'){
     await p.click('#step');await ready();
     assert.equal(await p.locator('#tick').textContent(),'2');
     assert.ok(original!==await read());
   }
   await p.keyboard.press("ArrowRight");await ready();
   const rotated=await read();
   assert.ok(original!==rotated);
   if(id==='voxel'){
     await p.reload();await ready();
     assert.equal(await p.locator('#model').inputValue(),id);
     assert.equal(await p.locator('#nodeLabel').textContent(),'Bricks');
     assert.ok(rotated===await read());
   }
   await p.click('#reset');await ready();
   assert.ok(original===await read());
 }
 } finally {await browser.close()}
})();
