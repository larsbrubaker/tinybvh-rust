const $=id=>document.getElementById(id);
const view=$('view'), overlay=$('overlay'), ctx=overlay.getContext('2d');
const presets={41909:12784,80105:26867,40261:12460,1716279:1092050,45809:14011};
let worker, yaw, pitch, zoom, mode=0, busy, pending, drag, pinned, ready, serial=0, point;
const clear=()=>{ctx.clearRect(0,0,1080,720);for(const id of ['face','depth','visited','tests']) $(id).textContent='–';serial++};
function pin(v){pinned=v;$('unpin').hidden=!v}
function status(s){$('status').textContent=s;$('status').hidden=!s}
function reset(){yaw=-0.45;pitch=1.05;zoom=1;point=null;pin(false);render()}
function render(preview=false){
  clear();
  if(!ready)return;
  const width=preview?300:1080;
  pending=[width,yaw,pitch,zoom,$('boxes').checked?+$('level').value:-1,mode];
  if(!busy)send();
}
function send(){
  busy=true;
  worker.postMessage({render:pending});
  pending=null;
}
function inspect(){
  if(!point||busy||!ready)return;
  worker.postMessage({probe:[(point.x-540)/720,(360-point.y)/720,yaw,pitch,zoom],id:++serial});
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
let localFile;
async function load(file){
  localFile=file;
  worker?.terminate();
  const w=worker=new Worker('./worker.js',{type:'module'});
  busy=ready=false;pending=null;reset();status('Loading mesh…');
  view.getContext('2d').clearRect(0,0,1080,720);
  $('nodes').textContent=$('faces').textContent='–';
  const id=$('model').value;
  const minimal=id==='minimal';
  $('sample').hidden=true;
  $('builder').disabled=minimal;
  if(minimal){$('builder').value='sah';zoom=1.55}
  $('credit').hidden=!!file||minimal;
  $('source').href='https://www.thingiverse.com/thing:'+presets[id];
  $('source').textContent='Model '+id+' · Public domain';
  w.onerror=()=>status('Renderer unavailable. Reload to retry.');
  w.onmessage=({data:d})=>{
    if(d.error){status(d.error);return}
    if(d.nodes){
      for(const k of ['nodes','faces'])$(k).textContent=d[k].toLocaleString();
      $('sample').hidden=!d.sample;
      $('sample').textContent=d.sample||'';
      ready=true;render();
    }else if(d.pixels){
      const width=Math.sqrt(d.pixels.length*3/8);
      const off=new OffscreenCanvas(width,width*2/3);
      off.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(d.pixels.buffer),width),0,0);
      view.getContext('2d').drawImage(off,0,0,1080,720);
      status('');busy=false;
      if(pending)send();else inspect();
    }else if(d.id===serial)drawProbe(d.probe);
  };
  try{
    if(minimal){w.postMessage({minimal:true});return}
    const source=file||await fetch(id+'.stl');
    if(file?.size>50000084)throw Error('STL exceeds one million triangles.');
    if(!file&&!source.ok)throw Error('Mesh unavailable. Choose another model.');
    const bytes=new Uint8Array(await source.arrayBuffer());
    if(w===worker){status('Building BVH…');w.postMessage({bytes,sah:$('builder').value==='sah'},[bytes.buffer])}
  }catch(e){if(w===worker)status(String(e))}
}
$('builder').onchange=()=>load(localFile);
$('model').onchange=()=>load();
$('file').onchange=e=>{
  const file=e.target.files[0];if(!file)return;
  $('model').selectedIndex=-1;e.target.value='';load(file);
};
$('reset').onclick=reset;
$('boxes').onchange=()=>render();
$('level').oninput=e=>{$('value').textContent=e.target.value;$('boxes').checked=true;render()};
$('probe').onchange=inspect;
$('unpin').onclick=()=>{pin(false);point=null;clear()};
const modes=[...$('modes').children];
modes.forEach((b,i)=>b.onclick=()=>{
  mode=i;modes.forEach(x=>x.setAttribute('aria-pressed',x===b));
  $('key').hidden=!i;$('key').textContent=i===1?'Max depth · 0 to 24+':'Nodes + triangle tests · 0 to 85+';
  render();
});
function coords(e){
  const r=overlay.getBoundingClientRect();
  return {x:(e.clientX-r.left)*1080/r.width,y:(e.clientY-r.top)*720/r.height};
}
overlay.onpointerdown=e=>{overlay.setPointerCapture(e.pointerId);drag={...coords(e),yaw,pitch}};
overlay.onpointermove=e=>{
  const p=coords(e);
  if(drag){
    const dx=p.x-drag.x,dy=p.y-drag.y;
    if(Math.hypot(dx,dy)>3||drag.moved){
      drag.moved=true;pin(false);point=null;
      yaw=drag.yaw-dx/155;pitch=drag.pitch-dy/155;render(true);
    }
  }else if(!pinned){point=p;inspect()}
};
overlay.onpointerup=e=>{
  if(drag?.moved)render();
  else{point=coords(e);pin(!pinned);inspect()}
  drag=null;
};
overlay.onpointercancel=()=>{drag=null;render()};
overlay.onpointerleave=()=>{if(!pinned&&!drag){point=null;clear()}};
let timer;
overlay.onwheel=e=>{
  e.preventDefault();zoom=Math.max(.35,Math.min(5,zoom*Math.exp(-e.deltaY*.001)));
  render(true);clearTimeout(timer);timer=setTimeout(()=>render(),120);
};
load();
