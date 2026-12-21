// The scene stays at the same upstream revision as the reference submodule.
const url='https://raw.githubusercontent.com/jbikker/tinybvh/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/testdata/cryteksponza.bin';
const $=id=>document.getElementById(id);
let controller;
export function selectExample(id,worker,status){
  controller?.abort();
  controller=new AbortController();
  const {signal}=controller;
  const grid=id==='instancing'||id==='instancing_double';
  const collision=id==='collide',viewer=id==='viewer',bundle=id==='raybundle';
  $('physics').hidden=!collision;
  const ascii=id==='renderer';
  $('ascii').hidden=!ascii;
  $('ascii').textContent='';
  $('reset').hidden=ascii;
  const active=ascii||bundle||viewer||collision||grid||id==='custom'||id==='custom_double';
  for(const name of ['explorer','modes','builder','overlay'])$(name).hidden=active;
  $('sphereControls').hidden=ascii||!active;
  $('view').width=viewer?1600:active?800:1080;
  $('view').height=bundle?800:viewer?900:active?600:720;
  $('hint').textContent=active?'WASD to move · R / F for height · Arrows to turn':'Drag to orbit · Middle drag to pan · Scroll to zoom · Click to pin';
  $('label').textContent=grid||collision?'Instances':active&&!viewer&&!bundle?'Spheres':'Triangles';
  if(!active)return false;
  $('key').hidden=true;
  $('credit').hidden=true;
  if(ascii){
    $('view').width=1080;$('view').height=720;
    $('label').textContent='Triangles';
    $('hint').textContent='120 × 50 characters · 16 samples per character';
    status('Tracing 96,000 rays…');
    worker.onmessage=({data:d})=>{
      if(signal.aborted)return;
      if(d.error){status(d.error);return}
      $('ascii').textContent=d.text;
      $('nodes').textContent=d.nodes.toLocaleString();
      $('faces').textContent=(152292).toLocaleString();
      $('report').textContent='259 spheres · 96,000 primary rays';
      status('');
    };
    worker.postMessage({renderer:true});
    return true;
  }
  const moves=[];
  let tracing=true,dirty=false,playing=false,tick=1;
  function play(active){
    playing=active;
    $('play').textContent=playing?'Pause':'Play';
    if(playing&&!tracing)step(32);
  }
  play(false);
  $('play').onclick=()=>play(!playing);
  function request(){
    if(tracing){dirty=true;return}
    tracing=true;
    worker.postMessage({moves:Uint8Array.from(moves)});
    status('Tracing…');
  }
  const keys={ArrowUp:17,ArrowDown:18,ArrowRight:19,ArrowLeft:20};
  function step(code){if(code===32)tick++;moves.push(code);request()}
  window.addEventListener('keydown',e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||e.repeat||e.target.matches('select,input'))return;
    const code=keys[e.key]||(/^[wasdrf]$/i.test(e.key)&&e.key.toUpperCase().charCodeAt(0));
    if(code){e.preventDefault();step(code)}
  },{signal});
  $('sphereControls').onclick=e=>{
    if(e.target.dataset.key)step(+e.target.dataset.key);
  };
  $('reset').addEventListener('click',()=>{moves.length=0;tick=1;play(false);request()},{signal});
  worker.onmessage=({data:d})=>{
    if(signal.aborted)return;
    if(d.error){status(d.error);return}
    $('view').getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(d.pixels.buffer),$('view').width),0,0);
    $('faces').textContent=(collision?2:grid?9:262267).toLocaleString();
    $('nodes').textContent=d.nodes.toLocaleString();
    status('');tracing=false;
    if(dirty){dirty=false;request();return}
    $('tick').textContent=tick;
    if(playing)requestAnimationFrame(()=>{if(!signal.aborted&&playing&&!tracing)step(32)});
  };
  status('Loading Crytek Sponza…');
  async function read(path){
    const response=await fetch(path,{signal});
    if(!response.ok)throw Error('Scene unavailable');
    return new Uint8Array(await response.arrayBuffer());
  }
  Promise.all([read(url),grid?read(new URL('bunny.bin',url)):new Uint8Array()]).then(([spheres,bunny])=>{
    if(signal.aborted)return;
    status(bundle?'Tracing 10,000 ray bundles…':viewer?'Tracing Sponza heatmap…':grid?'Tracing instances…':'Tracing spheres and shadows…');
    worker.postMessage({spheres,bunny,collision,viewer,bundle,wideFabs:new URLSearchParams(location.search).get('fabs')==='64',wide:id.endsWith('_double')},[spheres.buffer,bunny.buffer]);
  }).catch(e=>{if(!signal.aborted)status(String(e))});
  $('model').blur();
  return true;
}
