import init, {Viewer} from './pkg/tinybvh_demo.js';
const ready = init();
let scene;
onmessage = async ({data}) => {
  try {
    await ready;
    if (data.bytes || data.minimal) {
      const next = data.minimal ? Viewer.minimal() : new Viewer(data.bytes,data.sah);
      scene?.free();
      scene = next;
      postMessage({nodes:scene.nodes(),faces:data.minimal?8192:(data.bytes.length-84)/50,sample:data.minimal?scene.sample():null});
    } else if (data.probe) {
      postMessage({probe:scene.probe(...data.probe),id:data.id});
    } else {
      const pixels = scene.render(...data.render);
      postMessage({pixels},[pixels.buffer]);
    }
  } catch(error) { postMessage({error:String(error)}); }
};
