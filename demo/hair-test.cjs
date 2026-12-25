const {chromium}=require('playwright');
const fs=require('node:fs');
const cp=require('node:child_process');
const assert=require('node:assert/strict');

(async()=>{
  const full=!!process.env.OPENCL,width=full?1280:64;
  const args=process.env.METAL?['--enable-unsafe-webgpu','--use-angle=metal']:
    process.env.SOFTWARE?['--enable-unsafe-webgpu','--use-angle=swiftshader']:['--disable-webgpu'];
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM,args});
  fs.mkdirSync('target',{recursive:true});
  const exe='target/hair-browser-'+process.pid;
  try{
    if(full)cp.execFileSync('python3',['tests/hair.py',exe,'--opencl']);
    const page=await browser.newPage();
    await require('./pinned-assets.cjs')(page);
    page.setDefaultTimeout(180000);
    page.on('pageerror',e=>console.error(e.message));
    page.on('console',m=>{if(m.type()==='warning'||m.type()==='error')console.log(m.text().slice(0,300))});
    const base=process.argv[2]||'http://127.0.0.1:8743/';
    const testdata='https://raw.githubusercontent.com/jbikker/tinybvh/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/testdata/';
    await page.addInitScript(()=>{
      window.Worker=class extends Worker{
        constructor(...args){
          super(...args);
          this.addEventListener('message',({data})=>{if(data.error)window.failure=data.error;});
        }
      };
    });
    await page.goto(base);
    const wait=async()=>{
      await page.waitForFunction(()=>window.failure||document.querySelector('#status').hidden);
      const failure=await page.evaluate(()=>window.failure);
      if(failure)throw Error(failure);
    };
    await wait();
    const frame=()=>page.locator('#view').evaluate(async c=>{
      const bytes=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
      const hash=await crypto.subtle.digest('SHA-256',bytes);
      return new Uint8Array(hash).toHex();
    });
    const colors={
      curly:'ffe411a9f392d3abf059280908ad18789bc70c13f0a5d8c52593e593d3e4e9fe',
      straight:'2a40a28ed9e8d5dc54d8ec0819fd3bbf546636ab681027010fc8a0cf09814d35'
    };
    let expected,offset,diffs;
    await page.exposeFunction('compareHair',encoded=>{
      const chunk=Buffer.from(encoded,'base64');
      if(!expected.subarray(offset,offset+chunk.length).equals(chunk)){
        for(let i=0;i<chunk.length;i+=4){
          const a=chunk.readUInt32LE(i),b=expected.readUInt32LE(offset+i);
          const index=(offset+i)/4;
          if(a!==b&&diffs[index%12]++<1)console.log(Math.floor(index/12),index%12,a.toString(16),b.toString(16));
        }
      }
      offset+=chunk.length;
    });
    for(const style of ['curly','straight']){
      const name='strands_S_'+style+'.data';
      expected=full?cp.execFileSync(exe,['cpp-reference/testdata/'+name,'full'],{maxBuffer:48*1024*1024}):
        fs.readFileSync('tests/data/hair-m5-'+style+'.bin');
      diffs=Array(12).fill(0);offset=0;
      const backend=await page.evaluate(async ({width,url,gpu})=>{
        const {HairView,default:init}=await import('./pkg/tinybvh_demo.js');
        const {hairRenderer}=await import('./hair.js');
        await init();
        const data=await fetch(url);
        if(!data.ok)throw Error('Hair download failed');
        const scene=new HairView(new Uint8Array(await data.arrayBuffer()));
        const adapter=gpu?await navigator.gpu.requestAdapter():null;
        if(gpu&&!adapter)throw Error('Missing adapter');
        const view=await hairRenderer(scene,adapter,width);
        const records=new Uint8Array((await view.trace()).buffer);
        for(let i=0;i<records.length;i+=1048576)await window.compareHair(records.subarray(i,i+1048576).toBase64());
        scene.free();
        return adapter?(adapter.info?.isFallbackAdapter?'software':'hardware'):'cpu';
      },{width,url:testdata+name,gpu:!!(process.env.METAL||process.env.SOFTWARE)});
      console.log(backend,style,offset,'bytes, differing words',diffs);
      assert.equal(backend,process.env.METAL?'hardware':process.env.SOFTWARE?'software':'cpu');
      assert.equal(offset,expected.length);
      assert.deepEqual(diffs,Array(12).fill(0));
      const model='hair_'+style;
      if(style==='curly')await page.goto(base+'?model='+model);
      else await page.selectOption('#model',model);
      await wait();
      const report=await page.textContent('#report');
      console.log(report);
      assert.match(report,process.env.METAL?/^WebGPU · 1280/:/^Rust · WebAssembly/);
      assert.equal(await page.textContent('#faces'),style==='curly'?'98':'100');
      assert.equal(await page.textContent('#nodes'),style==='curly'?'34':'32');
      const initial=await frame();
      if(process.env.METAL){
        assert.equal(initial,colors[style]);
        const png=await page.locator('#view').evaluate(c=>c.toDataURL());
        fs.writeFileSync('target/hair-'+style+'.png',Buffer.from(png.split(',')[1],'base64'));
      }
      if(style==='curly'){
        await page.keyboard.press('ArrowRight');
        await wait();
        const rotated=await frame();
        assert.notEqual(rotated,initial);
        await page.reload();
        await wait();
        assert.equal(await page.inputValue('#model'),model);
        assert.equal(await frame(),rotated);
        await page.click('#reset');
        await wait();
        assert.equal(await frame(),initial);
        console.log('Rotation, refresh and reset passed');
      }
    }
  }finally{
    await browser.close();
    if(full&&fs.existsSync(exe))fs.unlinkSync(exe);
  }
})();
