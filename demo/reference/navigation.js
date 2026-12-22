// Camera controls are painted and hit-tested by agg-view3d. Only the scene
// goes to the worker, so hover and capture stay responsive during a build.
import init,{Hud} from './pkg/tinybvh_demo.js';
await init();
const hud=new Hud(),canvas=document.getElementById('navigation');
const ctx=canvas.getContext('2d');
let kind,frame,pressed,hover,change,fit,snapshot,interrupt;
function paint(){
  ctx.putImageData(new ImageData(new Uint8ClampedArray(hud.paint()),360),0,0);
  canvas.dataset.mode=hud.active_mode();
}
function cancel(){cancelAnimationFrame(frame);pressed=hover=null}
function animate(last){
  frame=requestAnimationFrame(now=>{
    if(hud.step((now-last)/1000)){paint();change(true);animate(now)}
    else change(false);
  });
}
export const nav={
  start(id,onchange,onfit,state,getState,stop){
    snapshot=getState;interrupt=stop;
    kind=id==='optimizer'?8:id.startsWith('hair_')?7:id==='gpu2'?6:id==='xray'?5:id==='voxel'?4:['viewer','raybundle','pt','wavefront'].includes(id)?3:id==='collide'?2:/custom|instancing|foliage/.test(id)?1:0;
    canvas.hidden=id==='renderer';
    change=onchange;fit=onfit;
    this.reset();
    if(state){hud.restore(state.pose,state.mode||'Rotate');paint()}
  },
  reset(){cancel();hud.reset(kind);paint()},
  pose:()=>hud.pose(),
  beginDrag(e,p){
    cancelAnimationFrame(frame);
    hud.begin_drag(p.x,720-p.y,e.button,e.metaKey||e.ctrlKey,e.shiftKey,e.altKey);
    paint();
    return hud.active_mode();
  },
  endDrag(){hud.end_drag();paint()},
  snapshot:()=>snapshot&&{pose:Array.from(hud.pose()),mode:hud.mode(),...snapshot()},
  orbit(x,y){cancel();hud.orbit(x,y);paint();change(true)}
};
const stage=document.getElementById('stage');
function route(e){
  if(canvas.hidden||e.button>0||!e.isPrimary)return;
  // Pointer capture takes priority over the HUD hit test, including the
  // final up event when the browser has already cleared the button mask.
  if(!pressed&&e.type!=='pointerdown'&&(e.type!=='pointermove'||e.buttons))return;
  const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)*180/r.width,y=(e.clientY-r.top)*180/r.height;
  const hit=hud.hit(x,y);
  if(!pressed&&!hit){
    if(hover){hud.pointer(1,x,y);paint();hover=null;stage.title=''}
    return;
  }
  e.stopPropagation();
  stage.title=hit;
  hover=hit;
  if(e.type==='pointerdown'){
    cancelAnimationFrame(frame);
    interrupt?.();
    stage.setPointerCapture(e.pointerId);
    pressed=hit;
    hud.pointer(0,x,y);
  }else if(e.type==='pointermove'){
    hud.pointer(1,x,y);
    if(pressed==='Cube')change(true);
  }else if(pressed){
    const action=pressed;
    pressed=null;
    if(e.type==='pointercancel')hud.pointer(3,x,y);
    else{
      hud.pointer(2,x,y);
      if(action==='Cube')animate(performance.now());
      else if(action===hit){
        if(hit==='Home')document.getElementById('reset').click();
        if(hit==='Fit')fit();
        if(hit==='Projection'||hit==='Turntable')change(false);
      }
    }
  }
  paint();
}
for(const t of ['pointerdown','pointermove','pointerup','pointercancel'])stage.addEventListener(t,route,true);

window.addEventListener('keydown',e=>{
  if(canvas.hidden||pressed||e.metaKey||e.altKey||e.ctrlKey||e.target.matches('select,input,textarea'))return;
  const key=e.key.toLowerCase();
  if(key==='home'||key==='0')document.getElementById('reset').click();
  else if(key==='f'){interrupt?.();fit()}
  else if(['t','o'].includes(key)){
    if(e.repeat)return;
    interrupt?.();hud.shortcut(key);paint();change(false);
  }else return;
  e.preventDefault();
});
