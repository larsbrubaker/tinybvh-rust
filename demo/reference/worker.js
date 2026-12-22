import {runBatch} from './batch.js';
import {hairRenderer} from './hair.js';
import {dragonRenderer} from './dragon.js';
import init, {WavefrontView,FoliageView,HairView,Dragons,Viewer,DobbView,VoxelView,PathTracer,SphereView,ascii_frame,example_pose} from './pkg/tinybvh_demo.js';
const ready = init();
let scene,dragonView,hairView,foliageNodes,optimizerMesh;
const references=new Map();
onmessage = async ({data}) => {
  try {
    await ready;
    if(data.optimizer){
      if(!optimizerMesh){
        const response=await fetch('./suzanne.bin');
        if(!response.ok)throw Error('Suzanne mesh unavailable');
        optimizerMesh=new Uint8Array(await response.arrayBuffer());
      }
      const {variant,bins,interior,sweep}=data.optimizer;
      if(!references.has(interior)){
        const reference=Viewer.optimizer(optimizerMesh,0,false);
        references.set(interior,reference.optimizer_stats(interior,false,false));
        reference.free();
      }
      let winner;
      if(sweep){
        const scores=scene.optimizer_sweep(interior,false,false);
        let best=references.get(interior)[2];
        winner=0;
        scores.forEach((score,i)=>{
          if(score<best){best=score;winner=16+i}
        });
      }
      const selected=winner??(variant==='baseline'?0:bins);
      const next=Viewer.optimizer(optimizerMesh,selected,!sweep&&variant==='proposal');
      const reselect=!!scene;
      if(!reselect)next.orbit(data.pose);
      if(scene){
        next.restore(data.pose,scene.offsets());
        scene.free();
      }
      scene=next;
      const reference=references.get(interior);
      const metrics=selected===0?reference:scene.optimizer_stats(interior,false,false);
      postMessage({metrics,reference,reselect,winner,nodes:scene.nodes(),faces:(optimizerMesh.length-4)/48,revision:data.revision});
    }else if(data.wavefront||scene instanceof WavefrontView){
      if(data.wavefront){
        const read=async name=>{
          const response=await fetch(new URL(name,data.wavefront));
          if(!response.ok)throw Error('Could not load '+name);
          return new Uint8Array(await response.arrayBuffer());
        };
        const [mesh,noise]=await Promise.all([read('cryteksponza.bin'),read('blue_noise_128x128x8_2d.raw')]);
        postMessage({progress:'Building the Sponza GPU layout…'});
        scene=new WavefrontView(mesh,noise);
        postMessage({progress:'Tracing the first sample…'});
      }
      example_pose(data.pose||new Float32Array());
      const pixels=scene.draw(data.tick);
      postMessage({pixels,nodes:scene.nodes()},[pixels.buffer]);
    }else if(data.foliage||foliageNodes){
      if(data.foliage){
        const read=async name=>{
          const response=await fetch(new URL(name,data.foliage));
          if(!response.ok)throw Error('Could not load '+name);
          return new Uint8Array(await response.arrayBuffer());
        };
        scene=new FoliageView();
        const uv=await fetch('./sky-uv.bin.gz');
        if(!uv.ok)throw Error('Could not load sky projection');
        const stream=uv.body.pipeThrough(new DecompressionStream('gzip'));
        scene.projection(new Uint32Array(await new Response(stream).arrayBuffer()));
        const model=await read('mangotree/scene.gltf');
        const doc=JSON.parse(new TextDecoder().decode(model));
        scene.file('scene.gltf',model);
        const [sky]=await Promise.all([read('sky_15.hdr'),...[...doc.buffers,...doc.images].map(async({uri})=>{
          scene.file(uri,await read('mangotree/'+uri));
        })]);
        postMessage({progress:data.volume?'Voxelizing mango tree…':data.masked?'Building leaf opacity maps…':'Building mango tree…'});
        foliageNodes=scene.build(sky,data.masked,data.volume);
      }
      example_pose(data.pose||new Float32Array());
      const pixels=scene.draw();
      postMessage({pixels,nodes:foliageNodes},[pixels.buffer]);
    }else if(data.hair||hairView){
      if(data.hair){
        const response=await fetch(data.hair);
        if(!response.ok)throw Error('Hair scene unavailable');
        scene=new HairView(new Uint8Array(await response.arrayBuffer()));
        postMessage({progress:'Tracing roving capsules…'});
        hairView=await hairRenderer(scene,await navigator.gpu?.requestAdapter());
      }
      example_pose(data.pose||new Float32Array());
      const {pixels,width,report}=await hairView.draw();
      postMessage({pixels,width,report,nodes:scene.nodes(),strands:scene.strands()},[pixels.buffer]);
    }else if(data.dragons||dragonView){
      if(data.dragons){
        const read=async name=>{
          const response=await fetch(new URL(name,data.dragons));
          if(!response.ok)throw Error('Failed to load '+name);
          return new Uint8Array(await response.arrayBuffer());
        };
        const [mesh,noise]=await Promise.all([read('dragon.bin'),read('blue_noise_128x128x8_2d.raw')]);
        if(noise.length!==128*128*8*4)throw Error('Invalid blue noise');
        postMessage({progress:'Building the dragon and 3,375 instances…'});
        scene=new Dragons(mesh);
        postMessage({progress:'Checking 17,775 primary and shadow rays…'});
        const adapter=await navigator.gpu?.requestAdapter();
        if(adapter){
          dragonView=await dragonRenderer(scene,mesh,noise,adapter);
          const records=dragonView.records;
          postMessage({progress:'Tracing the first sample…',records},[records.buffer]);
        }else{
          dragonView={report:'WebGPU unavailable · CPU depth',fallback:true,
            draw:()=>({pixels:scene.preview(),width:320})};
        }
      }
      example_pose(data.pose||new Float32Array());
      const {pixels,width}=await dragonView.draw(data.tick);
      postMessage({pixels,width,nodes:scene.nodes(),report:dragonView.report,fallback:dragonView.fallback},[pixels.buffer]);
    }else if(data.renderer){
      const stats=new Uint32Array(1);
      const text=ascii_frame(stats);
      postMessage({text,nodes:stats[0]});
    }else if(data.pathScene || data.spheres || data.tick){
      if(data.voxel){
        const response=await fetch(data.voxel);
        if(!response.ok)throw Error('Voxel car unavailable');
        const stream=response.body.pipeThrough(new DecompressionStream('gzip'));
        scene=new VoxelView(new Uint8Array(await new Response(stream).arrayBuffer()));
      }
      if(data.pathScene){
        scene=new PathTracer(data.reverse);
        const parts=['cryteksponza','dragon','lucy','bunny','legocar','armadillo','xyzrgb_dragon','suzanne','head'];
        for(const [i,name] of parts.entries()){
          postMessage({progress:`Loading mesh ${i+1} of ${parts.length} · ${name}…`});
          const response=await fetch(new URL(name+'.bin',data.pathScene));
          if(!response.ok)throw Error('Could not load '+name);
          scene.append(new Uint8Array(await response.arrayBuffer()));
        }
        postMessage({progress:'Building 1,697,195 triangles…'});
        scene.build();
        postMessage({progress:'Tracing the first sample…'});
      }
      if(data.spheres)scene=data.xray?new DobbView(data.spheres):new SphereView(data.spheres,data.wide,data.bunny,data.collision,data.wideFabs,data.viewer,data.bundle);
      example_pose(data.pose||new Float32Array());
      const pixels=scene.render(data.tick);
      postMessage({nodes:scene.nodes(),voxels:scene.voxels?.(),pixels},[pixels.buffer]);
    }else if (data.bytes || data.minimal) {
      scene = data.minimal ? Viewer.minimal() : new Viewer(data.bytes,data.method);
      const result=data.gpu?await runBatch(scene.batch(data.cw,data.precomputed),data.amd?scene.amd_nodes():null,data.cw?(data.precomputed?4:3):0):{sample:data.minimal?scene.sample():null};
      postMessage({nodes:scene.nodes(),rotated:scene.rotated(),faces:data.minimal?8192:(data.bytes.length-84)/50,...result});
    } else if (data.rebuild) {
      const start=performance.now();
      scene.rebuild(data.method);
      postMessage({rebuilt:true, nodes:scene.nodes(), rotated:scene.rotated(), ms:performance.now()-start, revision:data.revision});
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
