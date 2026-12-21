import init, {Viewer} from './pkg/tinybvh_demo.js';
const ready = init();
let scene;
onmessage = async ({data}) => {
  try {
    await ready;
    if (data.bytes) {
      const next = new Viewer(data.bytes);
      scene?.free();
      scene = next;
      postMessage({nodes:scene.nodes(),faces:(data.bytes.length-84)/50});
    } else if (data.probe) {
      postMessage({probe:scene.probe(...data.probe),id:data.id});
    } else {
      const pixels = scene.render(...data.render);
      postMessage({pixels},[pixels.buffer]);
    }
  } catch(error) { postMessage({error:String(error)}); }
};
