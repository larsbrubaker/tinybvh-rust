// Browser integration check only. Let the shipped WASM app draw the canvas.
const {chromium}=require('playwright');
const path=require('node:path');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM,args:process.env.METAL?['--enable-unsafe-webgpu','--use-angle=metal']:['--enable-unsafe-webgpu','--use-angle=swiftshader','--enable-unsafe-swiftshader',
 ...(process.platform==='linux'?['--enable-features=Vulkan','--use-vulkan=swiftshader','--disable-vulkan-surface']:[])]});
 try{
 const scale=Number(process.env.SCALE||1);
 const page=await browser.newPage({viewport:{width:1200,height:740},deviceScaleFactor:scale});
 const errors=[];
 page.on('pageerror',e=>{errors.push(String(e));console.error(e)});
 page.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text())}});
 await page.route('**/*',async route=>{
 const u=new URL(route.request().url());
 const file=process.env.FRAMES&&u.pathname.startsWith('/pkg/')?path.join(__dirname,'target/test-web',u.pathname):(u.pathname.startsWith('/frames/')||u.pathname.startsWith('/cubes/'))?path.join(__dirname,'target',u.pathname):u.hostname==='localhost'?path.join(__dirname,'site',u.pathname==='/'?'index.html':u.pathname):path.join(__dirname,'../cpp-reference/testdata',u.pathname.split('/testdata/').pop());
 await route.fulfill({path:file,headers:{'Access-Control-Allow-Origin':'*'}});
 });
 await page.goto('http://localhost/');
 await page.waitForFunction(w=>document.querySelector('canvas').width===w,1200*scale);
 const snap=async name=>{await page.waitForTimeout(850);return page.screenshot({path:process.env.SHOTS?path.join(process.env.SHOTS,name+'.png'):undefined})};
 if(process.env.CONTROLS){
 const corner=()=>page.screenshot({clip:{x:0,y:0,width:8,height:8}});
 await snap('light');const light=await corner();
 await page.emulateMedia({colorScheme:'dark'});
 await page.waitForTimeout(2250);
 const dark=await corner();assert(!light.equals(dark),'system dark mode');
 await page.mouse.click(1020,85);await snap('dark-menu');
 await page.mouse.move(1020,300);await page.mouse.wheel(0,110);await snap('scroll-middle');
 await page.mouse.wheel(0,960);await snap('scroll-end');
 await page.keyboard.press('Escape');
 await page.emulateMedia({colorScheme:'light'});
 await page.waitForTimeout(2250);
 assert(light.equals(await corner()),'return to light mode');
 await page.goto('http://localhost/');
 await page.waitForFunction(w=>document.querySelector('canvas').width===w,1200*scale);
 }
 if(process.env.MIXED||process.env.FRAMES){
 const count=await page.evaluate(async()=>{
   const api=await import('./pkg/tinybvh_explorer.js');
   const start=performance.now();
   while(performance.now()-start<120000){
     const n=api.check_mixed();
     if(n)return n;
     await new Promise(resolve=>setTimeout(resolve,20));
   }
   throw Error('mixed WebGPU readback timed out');
 });
 assert.equal(count,11880);
 console.log('Mixed WebGPU traversal matched',count,'rays');
 }
 const first=await snap('initial');
 await page.mouse.click(1020,85);const menu=await snap('menu');assert(!first.equals(menu));
 await page.mouse.click(1020,160);const next=await snap('scene');assert(!next.equals(first));
 await page.mouse.click(1010,259);await page.waitForTimeout(2500);const comparison=await snap('compare');assert(!comparison.equals(next));
 if(process.env.FRAMES){
 const models=require('node:fs').readdirSync(path.join(__dirname,'target/frames'));
 assert.equal(models.length,30);
 let mismatches=0;
 for(const id of models){
 if(process.env.ONLY&&!process.env.ONLY.split(',').includes(id))continue;
 await page.goto('http://localhost/?model='+id);
 const diff=await page.evaluate(async id=>{
 const api=await import('./pkg/tinybvh_explorer.js');
 const start=performance.now();
 for(;;){
 if(performance.now()-start>150000)throw Error('Timed out '+id);
 await new Promise(r=>setTimeout(r,100));
 if(document.querySelector('canvas').width===1200*devicePixelRatio&&api.scene_id()===id)break;
 }
 const actual=api.frame();
 const expected=new Uint8Array(await (await fetch('/frames/'+id)).arrayBuffer());
 let different=0,max=0;
 for(let i=0;i<actual.length;i++){if(actual[i]!==expected[i]){different++;max=Math.max(max,Math.abs(actual[i]-expected[i]));}}
 let cubeDiff=0;
 if(id!=='renderer'){
 const cube=api.cube();
 const reference=new Uint8Array(await (await fetch('/cubes/'+id)).arrayBuffer());
 if(cube.length!==reference.length||cube.length!==360*360*4)throw Error('Missing cube '+id);
 for(let i=0;i<cube.length;i++)if(cube[i]!==reference[i])cubeDiff++;
 }
 return [different,max,actual.length,expected.length,cubeDiff];
 },id);
 if(process.env.SHOTS&&['optimizer','pt','voxel','wavefront'].includes(id))await snap(id);
 if(process.env.CONTROLS&&id==='optimizer'){
 const searchButton=()=>page.screenshot({clip:{x:948,y:243,width:214,height:28}});
 const ready=await searchButton();
 await page.mouse.click(1020,257);
 await page.mouse.move(930,350);
 await snap('search');
 assert(!ready.equals(await searchButton()),'search did not start');
 const deadline=Date.now()+180000;
 while(!ready.equals(await searchButton())){
 if(Date.now()>deadline)throw Error('optimizer did not finish');
 await page.waitForTimeout(500);
 }
 await snap('best');
 }
 console.log(id,...diff);if(diff[0]||diff[2]!==diff[3]||diff[4])mismatches++;
 }
 assert.equal(mismatches,0);
 }
 assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
