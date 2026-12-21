// The scene stays at the same upstream revision as the reference submodule.
const url='https://raw.githubusercontent.com/jbikker/tinybvh/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/testdata/cryteksponza.bin';
const $=id=>document.getElementById(id);
let controller;
export function selectExample(id,worker,status){
  controller?.abort();
  controller=new AbortController();
  const {signal}=controller;
  const active=id==='custom'||id==='custom_double';
  for(const name of ['explorer','modes','builder','overlay'])$(name).hidden=active;
  $('sphereControls').hidden=!active;
  $('view').width=active?800:1080;
  $('view').height=active?600:720;
  $('hint').textContent=active?'WASD to move · R / F for height · Arrows to turn':'Drag to orbit · Middle drag to pan · Scroll to zoom · Click to pin';
  $('label').textContent=active?'Spheres':'Triangles';
  if(!active)return false;
  $('key').hidden=true;
  $('credit').hidden=true;
  const moves=[];
  let tracing=true,dirty=false;
  function request(){
    if(tracing){dirty=true;return}
    tracing=true;
    worker.postMessage({moves:Uint8Array.from(moves)});
    status('Tracing…');
  }
  const keys={ArrowUp:17,ArrowDown:18,ArrowRight:19,ArrowLeft:20};
  function step(code){moves.push(code);request()}
  window.addEventListener('keydown',e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||e.repeat||e.target.matches('select,input'))return;
    const code=keys[e.key]||(/^[wasdrf]$/i.test(e.key)&&e.key.toUpperCase().charCodeAt(0));
    if(code){e.preventDefault();step(code)}
  },{signal});
  $('sphereControls').onclick=e=>{
    if(e.target.dataset.key)step(+e.target.dataset.key);
  };
  $('reset').addEventListener('click',()=>{moves.length=0;request()},{signal});
  worker.onmessage=({data:d})=>{
    if(signal.aborted)return;
    if(d.error){status(d.error);return}
    $('view').getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(d.pixels.buffer),800),0,0);
    $('faces').textContent=(262267).toLocaleString();
    $('nodes').textContent=d.nodes.toLocaleString();
    status('');tracing=false;
    if(dirty){dirty=false;request()}
  };
  status('Loading Crytek Sponza…');
  fetch(url,{signal}).then(r=>{
    if(!r.ok)throw Error('Scene unavailable');
    return r.arrayBuffer();
  }).then(buffer=>{
    if(signal.aborted)return;
    status('Tracing spheres and shadows…');
    worker.postMessage({spheres:new Uint8Array(buffer),wide:id==='custom_double'},[buffer]);
  }).catch(e=>{if(!signal.aborted)status(String(e))});
  $('model').blur();
  return true;
}
