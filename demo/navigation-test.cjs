// Exercise the shared control at actual CSS coordinates, independent of DPR.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM});
  try{
    const page=await browser.newPage({deviceScaleFactor:2});
    const errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.goto(process.argv[2]||'http://127.0.0.1:8743/');
    const ready=()=>page.waitForFunction(()=>document.querySelector('#status').hidden);
    await ready();
    const hud=page.locator('#navigation');
    const click=async(x,y)=>{
      const r=await hud.boundingBox();
      await page.mouse.click(r.x+x*r.width/180,r.y+y*r.height/180);
    };
    async function overrides(){
      await click(33,54);
      const box=await page.locator('#view').boundingBox();
      const x=box.x+box.width*.4,y=box.y+box.height*.55;
      const state=()=>page.evaluate(async()=> (await import('./navigation.js')).nav.snapshot());
      for(const [button,keys,expected] of [
        ['left',['Meta'],'Rotate'],['left',['Meta','Shift'],'Translate'],
        ['left',['Meta','Alt'],'Scale'],['left',['Control','Shift','Alt'],'Translate'],
        ['right',[],'Rotate'],['right',['Shift'],'Translate'],['right',['Alt'],'Scale'],
        ['middle',[],'Translate']
      ]){
        const before=await state();
        await page.mouse.move(x,y);
        for(const key of keys)await page.keyboard.down(key);
        await page.mouse.down({button});
        assert.equal(await hud.getAttribute('data-mode'),expected,[button,...keys].join('+'));
        for(const key of keys.reverse())await page.keyboard.up(key);
        await page.mouse.move(x+25,y-18);
        assert.equal(await hud.getAttribute('data-mode'),expected);
        assert.equal((await state()).mode,'PartSelect','temporary tool must not be persisted');
        await page.mouse.up({button});
        assert.equal(await hud.getAttribute('data-mode'),'PartSelect');
        const after=await state();
        if(expected==='Rotate')assert.notDeepEqual(before.pose,after.pose);
        if(expected==='Scale')assert.ok(after.zoom>before.zoom);
        if(expected==='Translate' && before.offset?.length===2)assert.notDeepEqual(before.offset,after.offset);
      }
      await page.keyboard.down('Meta');
      await page.mouse.down();
      await page.evaluate(()=>window.dispatchEvent(new Event('blur')));
      assert.equal(await hud.getAttribute('data-mode'),'PartSelect');
      await page.mouse.up();
      await page.keyboard.up('Meta');
      const zoom=(await state()).zoom;
      await page.keyboard.press('Meta+=');
      assert.ok((await state()).zoom>zoom);
      await page.keyboard.press('Control+-');
      assert.ok(Math.abs((await state()).zoom-zoom)<1e-6);
      await click(23,116);
      console.log('Temporary camera modes, capture loss and zoom shortcuts passed');
    }
    const read=()=>page.locator('#view').evaluate(c=>c.toDataURL());
    const wait=async (image,match)=>page.waitForFunction(([src,same])=>
      (document.querySelector('#view').toDataURL()===src)===same,[image,match]);
    await page.selectOption('#builder','sah');
    await ready();
    await page.getByRole('button',{name:'Cost'}).click();
    await page.uncheck('#probe');
    await page.locator('#level').focus();
    await page.keyboard.press('ArrowRight');
    await page.locator('#level').blur();
    await click(112,28);
    await page.keyboard.press('ArrowLeft');
    await page.keyboard.press('Shift+ArrowUp');
    await page.keyboard.press('o');
    await page.keyboard.press('=');
    await page.waitForTimeout(1200);
    const moved=await read();
    await page.reload();await ready();
    assert.equal(await page.inputValue('#builder'),'sah');
    assert.equal(await page.inputValue('#level'),'3');
    assert.equal(await page.isChecked('#probe'),false);
    assert.equal(await hud.getAttribute('data-mode'),'Translate');
    assert.ok(moved===await read(),'mesh camera and display settings changed after refresh');
    console.log('Mesh camera and display settings survived refresh');
    await page.selectOption('#model','minimal');
    await ready();
    const original=await read();
    await overrides();await ready();
    for(const [x,y,mode] of [[33,54,'PartSelect'],[112,28,'Translate'],[147,54,'Scale'],[68,28,'Rotate']]){
      await click(x,y);
      assert.equal(await hud.getAttribute('data-mode'),mode);
    }
    await click(157,116);
    await wait(original,false);
    await click(23,116);
    await wait(original,true);
    await click(90,95);
    await wait(original,false);
    await page.waitForTimeout(400);
    await click(23,116);
    await wait(original,true);
    console.log('All four modes, projection, cube snap and Home passed');
    // A drag that starts on the scene still belongs to it over the cube.
    const area=await hud.boundingBox();
    await page.locator('#overlay').evaluate(c=>c.addEventListener('pointerup',()=>c.dataset.released='yes',{once:true}));
    await page.mouse.move(area.x-60,area.y+90);
    await page.mouse.down();
    await page.mouse.move(area.x+90,area.y+95);
    await page.mouse.up();
    assert.equal(await page.locator('#overlay').getAttribute('data-released'),'yes','HUD swallowed a captured release');
    await page.selectOption('#model','custom_double');
    await ready();
    const scene=await read();
    await click(157,116);
    await wait(scene,false);
    const turned=await read();
    await page.reload();await ready();
    assert.equal(await page.inputValue('#model'),'custom_double');
    assert.ok(turned===await read(),'example camera changed after refresh');
    for(const key of 'wasd')await page.keyboard.press(key);
    await ready();
    assert.ok(turned===await read(),'unexpected WASD movement');
    await click(23,116);
    await wait(scene,true);
    await overrides();
    assert.deepEqual(errors,[]);
    console.log('Double precision example projection and reset passed');
  }finally{await browser.close()}
})();
