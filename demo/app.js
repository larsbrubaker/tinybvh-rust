import {remember,restore,previous} from './preferences.js';
import {nav} from './navigation.js';
import {selectExample} from './spheres.js';
import {turntable} from './orbit.js';
const $=id=>document.getElementById(id);
const view=$('view'), overlay=$('overlay'), ctx=overlay.getContext('2d');
const presets={41909:12784,80105:26867,40261:12460,1716279:1092050,45809:14011};
let worker, zoom, mode=0, busy, pending, pinned, ready, serial=0, point;
const clear=()=>{ctx.clearRect(0,0,1080,720);for(const id of ['face','depth','visited','tests']) $(id).textContent='–';serial++};
function pin(v){pinned=v;$('unpin').hidden=!v}
function status(s){$('status').textContent=s;$('status').hidden=!s}
const minimalScene=id=>id.startsWith('minimal')||id.startsWith('cw_');
function reset(){nav.reset();zoom=minimalScene($('model').value)?1.55:1;point=null;pin(false);render()}
function render(preview=false){
  clear();
  if(!ready)return;
  const width=preview?300:1080;
  pending=[width,zoom,$('boxes').checked?+$('level').value:-1,mode];
  if(!busy)send();
}
function send(){
  busy=true;
  worker.postMessage({render:pending,revision});
  pending=null;
}
function inspect(){
  if(!point||busy||!ready)return;
  worker.postMessage({probe:[(point.x-540)/720,(360-point.y)/720,zoom],id:++serial});
}
function drawProbe(p){
  clear();
  $('face').textContent=p[0]<0?'Miss':'#'+p[0];
  $('depth').textContent=p[1];
  $('tests').textContent=p[2];
  $('visited').textContent=(p.length-3)/16;
  if($('probe').checked){
    ctx.strokeStyle='#b2ffed88';
    ctx.beginPath();
    for(let i=3;i<p.length;i+=16){
      const v=k=>[540+p[i+2*k]*720,360-p[i+2*k+1]*720];
      for(let k=0;k<8;k++)for(const bit of [1,2,4])if(!(k&bit)){
        ctx.moveTo(...v(k));ctx.lineTo(...v(k+bit));
      }
    }
    ctx.stroke();
  }
  ctx.beginPath();ctx.arc(point.x,point.y,7,0,Math.PI*2);
  ctx.lineWidth=2;ctx.strokeStyle='#fff';ctx.stroke();ctx.lineWidth=1;
}
let revision=0, rebuildInfo,offset,preferredBuilder;
function showTree(data){
  const oriented=$('model').value!=='optimizer'&&$('builder').value==='dobb';
  $('nodes').textContent=data.nodes.toLocaleString();
  $('rotatedRow').hidden=!oriented;
  if(oriented)$('rotated').textContent=data.rotated.toLocaleString();
  // A cut at depth 8 could draw millions of edges on an eight-way tree.
  $('level').max=oriented?3:8;
  $('level').value=Math.min(preferredLevel,+$('level').max);
  $('value').textContent=$('level').value;
}
async function load(file){
  $('rotatedRow').hidden=true;
  stop();revision++;rebuildInfo=null;$('report').textContent="";
  worker?.terminate();
  const w=worker=new Worker('./worker.js',{type:'module'});
  busy=ready=false;pending=null;reset();status('Loading mesh…');
  view.getContext('2d').clearRect(0,0,1080,720);
  $('nodes').textContent=$('faces').textContent='–';
  const id=$('model').value;
  const amd=id==='minimal_amd',cw=id.startsWith('cw_'),gpu=amd||cw||id==='minimal_gpu',minimal=minimalScene(id);
  $('export').hidden=true;
  $('export').textContent=cw?'Download hits and shadows':'Download 1,024 rays';
  $('export').onclick=null;
  $('sample').hidden=true;
  $('builder').disabled=true;
  w.onerror=()=>w===worker&&status('Renderer unavailable. Reload to retry.');
  const optimizer=id==='optimizer';
  $('optimizer').hidden=!optimizer;
  $('optimizer').disabled=true;
  const restored=previous(id);
  if(selectExample(id,w,status,nav,restored))return;
  $('builder').hidden=optimizer;
  const state=restored?.offset.length===9?restored:null;
  offset=state?.offset;
  if(state?.point&&Number.isFinite(state.point.x)&&Number.isFinite(state.point.y)){
    point=state.point;pin(true);
  }
  nav.start(id,preview=>{
    if(!ready)return;
    point=null;pin(false);
    worker.postMessage({orbit:nav.pose()});render(preview);
  },()=>{
    if(!ready)return;
    worker.postMessage({reset:true});
    worker.postMessage({orbit:nav.pose()});
    zoom=minimal?1.55:1;point=null;pin(false);render();
  },state,()=>({offset,zoom,point:pinned?point:null}),stop);
  $('key').hidden=mode===0;
  $('builder').value=preferredBuilder;
  if(minimal){$('builder').value='sah';zoom=1.55}
  if(state)zoom=state.zoom;
  $('credit').hidden=!!file||minimal||optimizer;
  $('source').href='https://www.thingiverse.com/thing:'+presets[id];
  $('source').textContent='Model '+id+' · Public domain';
  w.onmessage=({data:d})=>{
    if(w!==worker || (d.revision!==undefined && d.revision!==revision))return;
    if(d.rebuilt){
      rebuildInfo=d;
      showTree(d);
      ready=true;busy=false;render();return;
    }
    if(d.error){status(d.error);return}
    if(d.nodes){
      if(d.metrics){
        $('optimizer').disabled=false;
        if(d.winner!==undefined){
          $('variant').value=d.winner?'bins':'baseline';
          if(d.winner)$('bins').value=d.winner;
          binLabel();
        }
        const rows=$('optimizer').querySelectorAll('tbody tr');
        rows.forEach((row,i)=>{
          row.cells[1].textContent=d.reference[i].toFixed(3);
          row.cells[2].textContent=d.metrics[i].toFixed(3);
        });
        const change=(d.metrics[2]/d.reference[2]-1)*100;
        $('saving').textContent=change===0?'Same mean ray cost as baseline':Math.abs(change).toFixed(2)+'% '+(change<0?'lower':'higher')+' mean ray cost';
        if(d.winner!==undefined)$('saving').textContent=d.winner?
          'Best of 240 · '+$('saving').textContent:'No setting beat the baseline';
      }
      showTree(d);
      $('faces').textContent=d.faces.toLocaleString();
      $('sample').hidden=!d.sample;
      $('sample').textContent=d.sample||'';
      if(d.csv){
        $('report').textContent=d.details;
        $('export').hidden=false;
        $('export').onclick=()=>{
          const link=document.createElement('a');
          link.href=URL.createObjectURL(new Blob([d.csv],{type:'text/csv'}));
          link.download='tinybvh-rays.csv';link.click();
          setTimeout(()=>URL.revokeObjectURL(link.href),1000);
        };
      }
      if(state&&!d.reselect)w.postMessage({restore:state});
      ready=true;busy=false;$('builder').disabled=minimal||optimizer;render();
    }else if(d.pixels){
      offset=Array.from(d.offset);
      const width=Math.sqrt(d.pixels.length*3/8);
      const off=new OffscreenCanvas(width,width*2/3);
      off.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(d.pixels.buffer),width),0,0);
      view.getContext('2d').drawImage(off,0,0,1080,720);
      if(rebuildInfo){
        $('report').textContent=$('builder').selectedOptions[0].textContent+' rebuilt in '+Math.round(rebuildInfo.ms)+' ms';
        rebuildInfo=null;
      }
      status('');busy=false;
      if(pending)send();else inspect();
    }else if(d.id===serial)drawProbe(d.probe);
  };
  try{
    if(optimizer){optimize();return}
    if(minimal){if(gpu)status(cw?'Tracing primary and shadow rays…':'Tracing 1,024 rays…');w.postMessage({minimal:true,gpu,amd,cw,precomputed:id==='cw_transform'});return}
    const source=file||await fetch(id+'.stl');
    if(file?.size>50000084)throw Error('STL exceeds one million triangles.');
    if(!file&&!source.ok)throw Error('Mesh unavailable. Choose another model.');
    const bytes=new Uint8Array(await source.arrayBuffer());
    if(w!==worker)return;
    const small=bytes.length<84+3*50;
    $('builder').querySelector('[value=dobb]').disabled=small;
    if(small&&preferredBuilder==='dobb')$('builder').value='quick';
    if(w===worker){status('Building BVH…');w.postMessage({bytes,method:$('builder').selectedIndex},[bytes.buffer])}
  }catch(e){if(w===worker)status(String(e))}
}
function binLabel(){
  const baseline=$('variant').value==='baseline';
  $('bins').disabled=baseline;
  $('binValue').textContent=baseline?'–':(+$('bins').value/2).toFixed(1);
}
function optimize(sweep=false){
  stop();clear();ready=false;pending=null;binLabel();
  $('optimizer').disabled=true;
  status(sweep?'Comparing 240 bin settings on the same rays…':'Building Suzanne and tracing 256 rays…');
  const optimizer={sweep,bins:+$('bins').value,variant:$('variant').value,interior:$('raySet').value==='interior'};
  worker.postMessage({optimizer,pose:nav.pose(),revision:++revision});
}
$('bins').oninput=binLabel;
for(const name of ['bins','variant','raySet'])$(name).onchange=()=>optimize();
$('sweepBins').onclick=()=>optimize(true);
$('builder').onchange=()=>{
  preferredBuilder=$('builder').value;
  stop();clear();ready=false;pending=null;rebuildInfo=null;
  status('Rebuilding and tracing…');
  worker.postMessage({rebuild:true,method:$('builder').selectedIndex,revision:++revision});
};
$('model').onchange=()=>load();
$('file').onchange=e=>{
  const file=e.target.files[0];if(!file)return;
  $('model').selectedIndex=-1;e.target.value='';load(file);
};
$('reset').onclick=()=>{stop();if(ready){worker.postMessage({reset:true});reset()}};
$('boxes').onchange=()=>render();
$('level').oninput=e=>{preferredLevel=+e.target.value;$('value').textContent=e.target.value;$('boxes').checked=true;render()};
$('probe').onchange=inspect;
$('unpin').onclick=()=>{pin(false);point=null;clear()};
const modes=[...$('modes').children];
modes.forEach((b,i)=>b.onclick=()=>{
  mode=i;modes.forEach(x=>x.setAttribute('aria-pressed',x===b));
  $('key').hidden=!i;$('key').textContent=i===1?'Max depth · 0 to 24+':'Nodes + triangle tests · 0 to 85+';
  render();
});
function move(dx,dy){
  worker.postMessage({pan:[dx/(720*.39*zoom),dy/(720*.39*zoom)]});
}
const stop=turntable(overlay,{
  ready:()=>ready,
  hover(p){if(!pinned){point=p;if(p)inspect();else clear()}},
  pick(p){worker.postMessage({pick:[(p.x-540)/720,(360-p.y)/720,zoom]})},
  pin(p){point=p;pin(!pinned);inspect()},
  beginDrag:nav.beginDrag,endDrag:nav.endDrag,orbit:nav.orbit,
  pan(dx,dy){point=null;pin(false);move(dx,dy);render(true)},
  zoom(p,factor){
    const next=Math.max(.35,Math.min(5,zoom*factor));
    move((p.x-540)*(zoom/next-1),(360-p.y)*(zoom/next-1));
    zoom=next;render(true);
  },
  finish:()=>render()
});
const initial=restore();
let preferredLevel=+$('level').value;
preferredBuilder=$('builder').value;
modes[initial].click();
remember(()=>({mode,level:preferredLevel,builder:preferredBuilder,camera:nav.snapshot()}));
load();
