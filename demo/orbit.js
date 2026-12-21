// Match MatterCAD's turntable in its Y-up coordinates. Browser Y increases down.
export function turntable(canvas, controls) {
  let drag, fling, wheel;
  function stop() {
    clearTimeout(wheel);
    clearTimeout(fling);
    drag=null;
  }
  const coords=e=>{
    const r=canvas.getBoundingClientRect();
    return {x:(e.clientX-r.left)*1080/r.width,y:(e.clientY-r.top)*720/r.height};
  };
  const turn=(dx,dy)=>controls.orbit(-dx/(720*.225),-dy/(720*.225));
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointerdown=e=>{
    if(!controls.ready())return;
    stop();
    canvas.setPointerCapture(e.pointerId);
    const p=coords(e);
    drag={...p,id:e.pointerId,button:e.button,history:[]};
    controls.pick(p);
  };
  canvas.onpointermove=e=>{
    const p=coords(e);
    if(!drag){controls.hover(p);return}
    if(drag.id!==e.pointerId)return;
    const dx=p.x-drag.x,dy=p.y-drag.y;
    if(!drag.moved&&Math.hypot(dx,dy)<=3)return;
    drag.moved=true;
    Object.assign(drag,p);
    drag.history.push({...p,t:e.timeStamp});
    if(drag.history.length>4)drag.history.shift();
    if(drag.button===1)controls.pan(dx,-dy);
    else turn(dx,dy);
  };
  canvas.onpointerup=e=>{
    if(drag?.id!==e.pointerId)return;
    const {button,history,moved}=drag;
    drag=null;
    const p=coords(e);
    if(!moved){if(button===0)controls.pin(p);return}
    const first=history.find(v=>e.timeStamp-v.t<100);
    if(button===1||e.shiftKey||!first||first.t>=e.timeStamp){controls.finish();return}
    let vx=(p.x-first.x)/(e.timeStamp-first.t);
    let vy=(p.y-first.y)/(e.timeStamp-first.t);
    function coast(){
      if(vx*vx+vy*vy<.0003){controls.finish();return}
      turn(vx*1000/30,vy*1000/30);
      vx*=.85;vy*=.85;
      fling=setTimeout(coast,33);
    }
    fling=setTimeout(coast,33);
  };
  canvas.onpointercancel=()=>{stop();controls.finish()};
  canvas.onpointerleave=()=>{if(!drag)controls.hover(null)};
  canvas.onwheel=e=>{
    e.preventDefault();
    if(!controls.ready())return;
    stop();
    controls.zoom(coords(e),Math.pow(1.2,-e.deltaY/(e.deltaMode?3:100)));
    wheel=setTimeout(controls.finish,120);
  };
  return stop;
}
