import {runBatch} from './batch.js';
import init, {Viewer,SphereView,ascii_frame,example_pose} from './pkg/tinybvh_demo.js';
const ready = init();
let scene;
onmessage = async ({data}) => {
  try {
    await ready;
    if(data.renderer){
      const stats=new Uint32Array(1);
      const text=ascii_frame(stats);
      postMessage({text,nodes:stats[0]});
    }else if(data.spheres || data.tick){
      if(data.spheres)scene=new SphereView(data.spheres,data.wide,data.bunny,data.collision,data.wideFabs,data.viewer,data.bundle);
      example_pose(data.pose||new Float32Array());
      const pixels=scene.render(data.tick);
      postMessage({nodes:scene.nodes(),pixels},[pixels.buffer]);
    }else if (data.bytes || data.minimal) {
      scene = data.minimal ? Viewer.minimal() : new Viewer(data.bytes,data.method);
      const result=data.gpu?await runBatch(scene.batch(),data.amd?scene.amd_nodes():null):{sample:data.minimal?scene.sample():null};
      postMessage({nodes:scene.nodes(),faces:data.minimal?8192:(data.bytes.length-84)/50,...result});
    } else if (data.rebuild) {
      const start=performance.now();
      scene.rebuild(data.method);
      postMessage({rebuilt:true, nodes:scene.nodes(), ms:performance.now()-start, revision:data.revision});
    } else if (data.restore) scene.restore(data.restore.pose,data.restore.offset);
    else if (data.reset) scene.reset();
    else if (data.pick) scene.pick(...data.pick);
    else if (data.orbit) scene.orbit(data.orbit);
    else if (data.pan) scene.pan(...data.pan);
    else if (data.probe) {
      postMessage({probe:scene.probe(...data.probe),id:data.id});
    } else {
      const pixels = scene.render(...data.render);
      postMessage({pixels,offset:scene.offsets(),revision:data.revision},[pixels.buffer]);
    }
  } catch(error) { postMessage({error:String(error)}); }
};
