// Check the displayed WASM trees against pinned C++ optimizer output.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const cp=require('node:child_process');
const path=require('node:path');
(async()=>{
  const file=path.resolve('target/optimizer-'+process.pid+'.rows');
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM});
  try{
    cp.execFileSync('cargo',['test','--release','--test','optimizer'],{
      stdio:'inherit',env:{...process.env,TINYBVH_OPTIMIZER_ORACLE:file}
    });
    const bytes=fs.readFileSync(file);
    const cases=[];
    let offset=2;
    for(const interior of [true,false]){
      offset+=256*6*4;
      for(const [bins,proposal] of [[0,false],[16,false],[17,false],[67,false],[67,true],[255,false]]){
        const expected=[0,4,8].map(i=>bytes.readUInt32LE(offset+i));
        cases.push({bins,proposal,interior,expected});
        offset+=12+256*5*4;
      }
    }
    const sweep=Array.from({length:240},(_,i)=>bytes.readUInt32LE(bytes.length-960+4*i));
    const page=await browser.newPage();
    page.setDefaultTimeout(60000);
    const errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    const url=new URL(process.argv[2]||'http://127.0.0.1:8743/');
    url.searchParams.set('model','optimizer');
    await page.goto(url.href);
    const ready=()=>page.waitForFunction(()=>document.querySelector('#status').hidden);
    await ready();
    const results=await page.evaluate(async({cases,reverse,fused})=>{
      const {Viewer}=await import('./pkg/tinybvh_demo.js');
      const mesh=new Uint8Array(await (await fetch('./suzanne.bin')).arrayBuffer());
      const reference=Viewer.optimizer(mesh,0,false);
      const costs=reference.optimizer_sweep(false,reverse,fused);
      reference.free();
      const all=Array.from(new Uint32Array(costs.buffer,costs.byteOffset,costs.length));
      const metrics=cases.map(({bins,proposal,interior})=>{
        const view=Viewer.optimizer(mesh,bins,proposal);
        try{
          const values=view.optimizer_stats(interior,reverse,fused);
          return Array.from(new Uint32Array(values.buffer,values.byteOffset,3));
        }finally{view.free()}
      });
      return {metrics,all};
    },{cases,reverse:!!bytes[0],fused:!!bytes[1]});
    cases.forEach((c,i)=>assert.deepEqual(results.metrics[i],c.expected,JSON.stringify(c)));
    assert.deepEqual(results.all,sweep);
    await page.click('#sweepBins');
    await ready();
    assert.match(await page.textContent('#saving'),/Best of 240|No setting beat/);
    const rows=page.locator('#optimizer tbody tr');
    const pixels=()=>page.locator('#view').evaluate(el=>el.toDataURL());
    const first=await pixels();
    await page.selectOption('#variant','baseline');
    await ready();
    assert.ok(await page.isDisabled('#bins'));
    for(const row of await rows.all()){
      const cells=await row.locator('td').allTextContents();
      assert.equal(cells[0],cells[1]);
    }
    await page.selectOption('#variant','proposal');
    await ready();
    await page.selectOption('#raySet','interior');
    await ready();
    await page.locator('#bins').evaluate(el=>{
      el.value='17';
      el.dispatchEvent(new Event('change',{bubbles:true}));
    });
    await ready();
    assert.equal(await page.textContent('#binValue'),'8.5');
    await page.getByRole('button',{name:'Cost',exact:true}).click();
    await page.waitForFunction(first=>document.querySelector('#view').toDataURL()!==first,first);
    const stats=await rows.allTextContents();
    await page.reload();
    await ready();
    assert.equal(await page.inputValue('#model'),'optimizer');
    assert.equal(await page.inputValue('#variant'),'proposal');
    assert.equal(await page.inputValue('#raySet'),'interior');
    assert.equal(await page.inputValue('#bins'),'17');
    assert.deepEqual(await rows.allTextContents(),stats);
    await page.selectOption('#model','minimal');
    await ready();
    assert.ok(await page.isHidden('#optimizer'));
    assert.deepEqual(errors,[]);
    console.log('Optimizer matched 36 C++ metrics, all 240 bin costs and restored the selected tree, bins and ray set');
  }finally{
    fs.rmSync(file,{force:true});
    await browser.close();
  }
})()
