// Run with Playwright installed against the locally served demo/site.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    await page.addInitScript(() => {
      window.framesDrawn=[];
      const draw = CanvasRenderingContext2D.prototype.drawImage;
      CanvasRenderingContext2D.prototype.drawImage = function(...args) {
        draw.apply(this,args);
        if (this.canvas.id === 'view' && args[0].width === 1080)
          window.framesDrawn.push(this.canvas.toDataURL());
      };
    });
    await page.goto(process.argv[2] || 'http://127.0.0.1:8743/');
    const wait = () => page.waitForFunction(()=>document.querySelector('#status').hidden);
    await wait();
    // A display mode change renders asynchronously without a loading banner.
    // Wait for the full-resolution draw, even when the mode is already active.
    const models=await page.locator('#model option').evaluateAll(options=>
      options.map(o=>o.value).filter(value=>/^\d+$/.test(value)));
    assert.ok(models.length>=5);
    for(const id of models){
      await page.selectOption('#model',id);
      await wait();
      for(const name of ['Shaded','Depth','Cost']){
        const before=await page.evaluate(()=>framesDrawn.length);
        await page.getByRole('button',{name,exact:true}).click();
        await page.waitForFunction(n=>framesDrawn.length>n,before);
      }
      assert.equal(await page.evaluate(()=>new Set(framesDrawn.slice(-3)).size),3,id);
      console.log(id,'three distinct views');
      await page.evaluate(()=>{framesDrawn.length=0});
    }
    await page.getByRole('button',{name:'Shaded',exact:true}).click();
    await page.waitForFunction(()=>framesDrawn.length===1);
    await page.selectOption('#model','45809');
    await wait();
    await page.getByRole('button',{name:'Cost'}).click();
    await page.waitForFunction(()=>framesDrawn.length===3);
    const canvas = page.locator('#overlay');
    const box = await canvas.boundingBox();
    const x=box.x+box.width/2, y=box.y+box.height/2;
    await page.mouse.move(x,y);
    await page.mouse.down();
    await page.mouse.move(x+70,y+40);
    await page.mouse.up();
    await page.waitForFunction(()=>framesDrawn.length===4);
    await canvas.click();
    await page.waitForFunction(()=>document.querySelector('#visited').textContent!=='–');
    const count=()=>page.locator('#nodes').textContent();
    const before=await count();
    const original=await page.evaluate(()=>framesDrawn.length-1);
    for (const builder of ['sah','sweep','hploc','neon','bonsai','hq','optimized','presplit','dobb','quick']) {
      const n=await page.evaluate(()=>framesDrawn.length);
      await page.selectOption('#builder',builder);
      await page.waitForFunction(n=>framesDrawn.length>n,n);
      await wait();
      console.log(builder,await count());
      if(builder==='dobb'){
        const rotated=Number((await page.locator('#rotated').textContent()).replace(/[^0-9]/g,''));
        assert.ok(rotated>0,'expected oriented nodes');
        assert.ok(await page.locator('#rotatedRow').isVisible());
      }
      if(builder!=='optimized')assert.equal(await count()===before,builder==='quick');
      else assert.equal(await count(),before,'reinsertion preserves node count');
      assert.ok(await page.evaluate(()=>framesDrawn.at(-1)!==framesDrawn.at(-2)));
      assert.ok(await page.locator('#unpin').isVisible(),'switch lost pinned ray');
      await page.waitForFunction(()=>document.querySelector('#visited').textContent!=='–');
    }
    assert.ok(await page.evaluate(i=>framesDrawn.at(-1)===framesDrawn[i],original),'camera changed');
    await page.selectOption('#builder','dobb');
    await wait();
    const nodes=await count();
    const n=await page.evaluate(()=>framesDrawn.length);
    await page.locator('#level').evaluate(input=>{
      input.value='3';
      input.dispatchEvent(new Event('input',{bubbles:true}));
    });
    await page.waitForFunction(n=>framesDrawn.length>n,n);
    assert.ok(await page.evaluate(()=>framesDrawn.at(-1)!==framesDrawn.at(-2)),'missing oriented overlay');
    await page.reload();
    await wait();
    assert.equal(await count(),nodes);
    assert.equal(await page.inputValue('#builder'),'dobb');
    assert.equal(await page.inputValue('#level'),'3');
    assert.ok(await page.isChecked('#boxes'));
    assert.ok(await page.locator('#unpin').isVisible());
    await page.waitForFunction(()=>Number(document.querySelector('#visited').textContent)>0);
    assert.deepEqual(errors,[]);
  } finally {await browser.close()}
})();
