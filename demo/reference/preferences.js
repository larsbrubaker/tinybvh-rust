// Save only the current preset and camera. Never persist a local file or path.
const key='tinybvh.explorer.v1';
const $=id=>document.getElementById(id);
function read(){
  try{return JSON.parse(localStorage.getItem(key))||{}}catch{return {}}
}
const saved=read();
export function restore(){
  for(const id of ['model','builder','variant','raySet']){
    const input=$(id);
    if([...input.options].some(o=>o.value===saved[id]))input.value=saved[id];
  }
  // A README link opens its example once. Subsequent refreshes restore
  // the user's latest selection and camera, including switches to other models.
  if(Number.isInteger(saved.bins))$('bins').value=saved.bins;
  const url=new URL(location.href);
  const preset=url.searchParams.get('model');
  if(preset&&[...$('model').options].some(o=>o.value===preset)){
    $('model').value=preset;
    saved.model=null;
    url.searchParams.delete('model');
    history.replaceState(history.state,'',url);
  }
  for(const id of ['boxes','probe'])if(typeof saved[id]==='boolean')$(id).checked=saved[id];
  if(Number.isInteger(saved.level))$('value').textContent=$('level').valueAsNumber=Math.max(0,Math.min(8,saved.level));
  return [0,1,2].includes(saved.mode)?saved.mode:0;
}
export function previous(id){
  if(!id||id!==saved.model)return;
  const state=saved.camera;
  saved.model=null;
  const valid=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(x=>Number.isFinite(x)&&Math.abs(x)<1e5);
  if(!state||!valid(state.pose,6)||Math.abs(Math.hypot(...state.pose.slice(0,4))-1)>.0001)return;
  if(!valid(state.offset,2)&&!valid(state.offset,9))return;
  if(!Number.isFinite(state.zoom)||state.zoom<.25||state.zoom>10)return;
  return state;
}
export function remember(snapshot){
  let timer;
  function save(){
    const model=$('model').value;
    if(!model)return;
    const state={model,bins:+$('bins').value,variant:$('variant').value,raySet:$('raySet').value,boxes:$('boxes').checked,probe:$('probe').checked,level:+$('level').value,...snapshot()};
    try{localStorage.setItem(key,JSON.stringify(state))}catch{/* Private browsing or disabled storage. */}
  }
  window.addEventListener('pagehide',save);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)save()});
  for(const event of ['change','pointerup','keyup','wheel','click']){
    window.addEventListener(event,()=>{clearTimeout(timer);timer=setTimeout(save,500)},true);
  }
}
