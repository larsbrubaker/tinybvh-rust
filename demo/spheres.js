import {turntable} from './orbit.js';
// The scene stays at the same upstream revision as the reference submodule.
const url='https://raw.githubusercontent.com/jbikker/tinybvh/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/testdata/cryteksponza.bin';
const $=id=>document.getElementById(id);
let controller;
export function selectExample(id,worker,status,nav,restored){
  controller?.abort();
  controller=new AbortController();
  const {signal}=controller;
  const grid=id==='instancing'||id==='instancing_double';
  const collision=id==='collide',viewer=id==='viewer',bundle=id==='raybundle';
  const foliage=id.startsWith('foliage');
  $('mangoCredit').hidden=!foliage;
  const hair=id==='hair_curly'||id==='hair_straight';
  const wavefront=id==='wavefront',dragons=id==='gpu2',pt=id==='pt'||dragons||wavefront,voxel=id==='voxel',xray=id==='xray';
  $('nodeLabel').textContent=foliage?'BLAS nodes':dragons?'TLAS nodes':voxel?'Bricks':'BVH nodes';
  $('physics').hidden=!collision&&!pt;
  $('timeTitle').textContent=pt?'Path tracing':'Sphere collision';
  $('timeLabel').textContent=pt?'Samples per pixel':'Tick';
  $('step').textContent=pt?'Add sample':'Step';
  const ascii=id==='renderer';
  $('ascii').hidden=!ascii;
  $('ascii').textContent='';
  $('reset').hidden=ascii;
  const active=foliage||hair||xray||voxel||pt||ascii||bundle||viewer||collision||grid||id==='custom'||id==='custom_double';
  for(const name of ['explorer','modes','builder','overlay'])$(name).hidden=active;
  $('sphereControls').hidden=ascii||!active;
  $('view').width=wavefront?1280:xray?400:viewer?1600:active?800:1080;
  $('view').height=wavefront?720:xray?400:bundle?800:viewer?900:active?600:720;
  $('hint').textContent='Arrows rotate · Shift + arrows pan · + / − zoom · F fit · O projection · T turntable · Home reset';
  $('label').textContent=foliage?'Triangles':hair?'Strands':voxel?'Voxels':dragons||grid||collision?'Instances':active&&!xray&&!viewer&&!bundle&&!pt?'Spheres':'Triangles';
  if(!active)return false;
  $('key').hidden=true;
  $('exampleInfo').textContent=hair?'Each strand follows a cubic B-spline. The ray tests short capsules along the curve, then the surface normal determines the color.':dragons?'One 871,306-triangle dragon repeated in a 15 × 15 × 15 grid. WebGPU traces three bounces with area lighting. Use Refine to accumulate samples.':xray?'Brighter blue means the camera ray tested more leaves. As in the benchmark, nodes without leaf slots stay axis-aligned. Try DOBB in the mesh explorer for rotated boxes.':voxel?'The ray skips empty regions, then visits 8 × 8 × 8 bricks to find the first colored voxel.':pt?'Nine meshes in Sponza · 78 MiB. Each sample adds two diffuse bounces. Move the camera to start a new accumulation.':collision?'Step through the sphere collision or play the simulation.':
    grid?'Eight instanced bunnies in the Sponza courtyard.':
    viewer?'The heatmap shows the traversal cost of each ray. White pixels are misses.':
    bundle?'Surface normals rendered with packets of 64 rays.':
    'One sphere per triangle in Crytek’s Sponza scene. Shadow rays test occlusion against the same tree.';
  $('credit').hidden=true;
  if(ascii){
    nav.start(id);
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
  const state=restored?.offset.length===2?restored:null;
  let pose,offsetX=0,offsetY=0,zoom=1;
  const panScale=foliage?26/18:hair?40/18:voxel?0.45/18:1;
  const current=()=>Float32Array.of(...nav.pose().slice(0,5),offsetX,offsetY,zoom);
  function change(){
    if(pt)tick=1;
    pose=current();
    request();
  }
  function fit(){offsetX=offsetY=0;zoom=1;change()}
  nav.start(id,change,fit,state,()=>({zoom,offset:[offsetX,offsetY],adjusted:!!pose,tick}),()=>stop());
  if(state){
    [offsetX,offsetY]=state.offset;zoom=state.zoom;
    if(state.adjusted)pose=current();
  }
  const view=$('view');
  const stop=turntable(view,{
    ready:()=>!signal.aborted,
    beginDrag:nav.beginDrag,endDrag:nav.endDrag,orbit:nav.orbit,
    pick(){},hover(){},finish(){},
    pin(p){
      offsetX+=(p.x/1080-.5)*30*panScale*(viewer?1600/900:1)/zoom;
      offsetY+=(.5-p.y/720)*24*panScale/zoom;
      change();
    },
    pan(dx,dy){
      offsetX-=dx/1080*30*panScale*(viewer?1600/900:1)/zoom;
      offsetY-=dy/720*24*panScale/zoom;
      change();
    },
    zoom(p,f){zoom=Math.max(.25,Math.min(10,zoom*f));change()}
  },signal);
  signal.addEventListener('abort',()=>{
    stop();
    for(const key of ['onpointerdown','onpointermove','onpointerup','onpointercancel','onpointerleave','onwheel','oncontextmenu'])view[key]=null;
  });
  let tracing=true,dirty=false,playing=false,tick=collision&&Number.isInteger(state?.tick)?Math.min(100000,Math.max(1,state.tick)):1;
  function play(active){
    playing=active;
    $('play').textContent=playing?'Pause':pt?'Refine':'Play';
    if(playing&&!tracing)step();
  }
  play(false);
  $('play').onclick=()=>play(!playing);
  function request(){
    if(tracing){dirty=true;return}
    tracing=true;
    worker.postMessage({pose,tick});
    status('Tracing…');
  }
  function step(){if(pt&&tracing)return;tick++;request()}
  $('step').onclick=step;
  $('reset').addEventListener('click',()=>{
    stop();nav.reset();pose=undefined;zoom=1;offsetX=offsetY=0;
    tick=1;play(false);request()
  },{signal});
  worker.onmessage=({data:d})=>{
    if(signal.aborted)return;
    if(d.progress){status(d.progress);return}
    if(d.error){status(d.error);return}
    if(wavefront)$('report').textContent='BVH_GPU · WebAssembly · 1280 × 720';
    if(foliage)$('report').textContent='Rust · WebAssembly · 800 × 600';
    if(hair){
      if(view.width!==d.width){view.width=d.width;view.height=d.width*9/16;}
      $('report').textContent=d.report;
    }
    if(dragons){
      if(view.width!==d.width){view.width=d.width;view.height=d.width*9/16;}
      $('report').textContent=d.report;
      $('physics').hidden=d.fallback;
      if(d.fallback)$('exampleInfo').textContent='CPU depth preview of 3,375 instances. Enable WebGPU for progressive lighting.';
    }
    $('view').getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(d.pixels.buffer),$('view').width),0,0);
    $('faces').textContent=(foliage?130451:hair?d.strands:dragons?3375:voxel?d.voxels:wavefront?262269:pt?1697195:collision?2:grid?9:262267).toLocaleString();
    $('nodes').textContent=d.nodes.toLocaleString();
    status('');tracing=false;
    if(dirty){dirty=false;request();return}
    $('tick').textContent=tick;
    if(playing)requestAnimationFrame(()=>{if(!signal.aborted&&playing&&!tracing)step()});
  };
  if(wavefront){
    $('exampleInfo').textContent='A rectangular light illuminates the Sponza courtyard. Rust traces primary, bounce and shadow rays in a web worker using the packed GPU layout. Refine adds samples until you pause or move the camera.';
    status('Loading Sponza and blue noise…');
    worker.postMessage({pose,tick,wavefront:url});
    $('model').blur();
    return true;
  }
  if(foliage){
    $('exampleInfo').textContent=id==='foliage_raw'?
      'The original first launch skips leaf masks. Magenta marks transparent texels hit by a ray.':
      id==='foliage_voxel'?'Rays sweep the tree along three axes to color a 256 × 256 × 256 voxel grid.':
      'Each leaf triangle has a 32 × 32 opacity map. Rays pass through gaps in the leaf texture before shading the next surface.';
    status('Loading mango tree and HDR sky · 57 MiB…');
    worker.postMessage({pose,foliage:url,masked:id!=='foliage_raw',volume:id==='foliage_voxel'});
    $('model').blur();
    return true;
  }
  if(hair){
    status('Loading hair strands…');
    const file='strands_S_'+id.slice(5)+'.data';
    worker.postMessage({pose,hair:new URL(file,url).href});
    $('model').blur();
    return true;
  }
  if(dragons){
    status('Loading dragon and blue noise…');
    worker.postMessage({pose,tick,dragons:url});
    $('model').blur();
    return true;
  }
  if(voxel){
    status('Loading voxel car…');
    worker.postMessage({pose,tick,voxel:new URL('voxels/legocar.bin',url).href});
    $('model').blur();
    return true;
  }
  if(pt){
    status('Loading path tracer…');
    worker.postMessage({pose,tick,pathScene:url,reverse:new URLSearchParams(location.search).get('rng')==='reverse'});
    $('model').blur();
    return true;
  }
  status('Loading Crytek Sponza…');
  async function read(path){
    const response=await fetch(path,{signal});
    if(!response.ok)throw Error('Scene unavailable');
    return new Uint8Array(await response.arrayBuffer());
  }
  Promise.all([read(url),grid?read(new URL('bunny.bin',url)):new Uint8Array()]).then(([spheres,bunny])=>{
    if(signal.aborted)return;
    status(xray?'Building the Sponza X-ray…':bundle?'Tracing 10,000 ray bundles…':viewer?'Tracing Sponza heatmap…':grid?'Tracing instances…':'Tracing spheres and shadows…');
    worker.postMessage({pose,tick,xray,spheres,bunny,collision,viewer,bundle,wideFabs:new URLSearchParams(location.search).get('fabs')==='64',wide:id.endsWith('_double')},[spheres.buffer,bunny.buffer]);
  }).catch(e=>{if(!signal.aborted)status(String(e))});
  $('model').blur();
  return true;
}
