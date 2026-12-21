import init, {Viewer} from './pkg/tinybvh_demo.js';
const ready = init();
let scene;
onmessage = async ({data}) => {
  try {
    await ready;
    if (data.bytes || data.minimal) {
      scene = data.minimal ? Viewer.minimal() : new Viewer(data.bytes,data.sah);
      postMessage({nodes:scene.nodes(),faces:data.minimal?8192:(data.bytes.length-84)/50,sample:data.minimal?scene.sample():null});
    } else if (data.rebuild) {
      const start=performance.now();
      scene.rebuild(data.sah);
      postMessage({rebuilt:true, nodes:scene.nodes(), ms:performance.now()-start, revision:data.revision});
    } else if (data.reset) scene.reset();
    else if (data.pick) scene.pick(...data.pick);
    else if (data.orbit) scene.orbit(...data.orbit);
    else if (data.pan) scene.pan(...data.pan);
    else if (data.probe) {
      postMessage({probe:scene.probe(...data.probe),id:data.id});
    } else {
      const pixels = scene.render(...data.render);
      postMessage({pixels,revision:data.revision},[pixels.buffer]);
    }
  } catch(error) { postMessage({error:String(error)}); }
};
