// gpu2: 3,375 BLASInstance records all refer to the same compressed tree.
// Each record uses twelve 16-byte rows, including two rows of padding.
@group(0) @binding(6) var<storage,read> order:array<u32>;
@group(0) @binding(7) var<storage,read> instances:array<vec4f>;

fn transformPoint(i:u32,v:vec3f)->vec3f{
    let a=instances[i];
    let b=instances[i+1u];
    let c=instances[i+2u];
    let d=instances[i+3u];
    let p=vec3f(dot3(a.xyz,v)+a.w,dot3(b.xyz,v)+b.w,dot3(c.xyz,v)+c.w);
    let w=dot3(d.xyz,v)+d.w;
    if w==1.{return p;}
    return p*quotient(1.,w);
}
fn transformVector(i:u32,v:vec3f)->vec3f{
    return vec3f(dot3(instances[i].xyz,v),dot3(instances[i+1u].xyz,v),dot3(instances[i+2u].xyz,v));
}
fn inverseDir(v:vec3f)->vec3f{
    let cap=bitcast<f32>(227u<<23u);
    return clamp(vec3f(quotient(1.,v.x),quotient(1.,v.y),quotient(1.,v.z)),vec3f(-cap),vec3f(cap));
}
fn tlasBox(lo:vec3f,hi:vec3f,o:vec3f,inv:vec3f,limit:f32)->f32{
    let a=(lo-o)*inv;
    let b=(hi-o)*inv;
    let l=min(a,b);
    let h=max(a,b);
    let t=max(max(l.x,l.y),max(l.z,0.));
    return select(1e30,t,t<=min(min(h.x,h.y),min(h.z,limit)));
}

fn traceGrid(ray:Ray,shadow:bool)->Hit{
    var hit=ray.hit;
    var stack:array<u32,32>;
    var sp=0u;
    var index=0u;
    loop {
        if (index & 0x80000000u)!=0u{
            let first=index&0xffffffu;
            let count=(index>>24u)&127u;
            for(var j=0u;j<count;j++){
                let id=order[first+j];
                let base=id*12u+4u;
                let o=transformPoint(base,ray.origin.xyz);
                let d=transformVector(base,ray.direction.xyz);
                let local=Ray(vec4f(o,1.),vec4f(d,0.),vec4f(inverseDir(d),1.),Hit(hit.t,0.,0.,0u));
                let h=traceWide(local,shadow);
                if h.t<hit.t{
                    hit=h;
                    // traverse_tlas.cl packs eight instance bits, even though
                    // the example sets INST_IDX_BITS to 12 in its C++ driver.
                    hit.prim+=id<<24u;
                    if shadow||h.t<0.{return hit;}
                }
            }
        }else{
            let node=nodes[index];
            let a=tlasBox(node.lo0,node.hi0,ray.origin.xyz,ray.inv.xyz,hit.t);
            let b=tlasBox(node.lo1,node.hi1,ray.origin.xyz,ray.inv.xyz,hit.t);
            if min(a,b)<1e30{
                if max(a,b)<1e30{
                    if sp>=32u{return Hit(-1.,0.,0.,0u);}
                    stack[sp]=select(node.right,node.left,b<a);
                    sp++;
                }
                index=select(node.left,node.right,b<a);
                continue;
            }
        }
        if sp==0u{break;}
        sp--;
        index=stack[sp];
    }
    return hit;
}
@compute @workgroup_size(64)
fn checkGrid(@builtin(global_invocation_id) id:vec3u){
    if id.x>=arrayLength(&rays){return;}
    let ray=rays[id.x];
    let shadow=id.x>=arrayLength(&rays)/2u;
    var hit=traceGrid(ray,shadow);
    if shadow&&hit.t>=0.{hit.t=select(0.,1.,hit.t<ray.hit.t);}
    rays[id.x].hit=hit;
}

// wavefront2.cl. Keep one path per invocation across the three extensions.
// Resolve its shadow contributions after the last bounce in generation order.
struct Camera {
    eye:vec4f, dir:vec4f, right:vec4f, up:vec4f,
    width:u32,height:u32,sampleIndex:u32,frameIndex:u32
}
@group(0) @binding(8) var<storage,read> mesh:array<Vertex>;
@group(0) @binding(9) var<storage,read> noise:array<u32>;
@group(0) @binding(10) var<storage,read_write> sum:array<vec4f>;
@group(0) @binding(11) var<uniform> camera:Camera;

fn wang(value:u32)->u32{
    var s=(value^61u)^(value>>16u);
    s*=9u;
    s^=s>>4u;
    s*=0x27d4eb2du;
    return s^(s>>15u);
}
fn random(seed:ptr<function,u32>)->f32{
    var s=*seed;
    s^=s<<13u;s^=s>>17u;s^=s<<5u;
    *seed=s;
    return f32(s)*2.3283064365387e-10f;
}
fn blue(id:u32,page:u32)->vec2f{
    let x=(id%camera.height)&127u;
    let y=(id/camera.height)&127u;
    let v=noise[(page<<14u)+(y<<7u)+x];
    return vec2f(f32(v>>16u),f32((v>>8u)&255u))*0.00392;
}
fn samples(id:u32,state:u32,bounce:u32)->vec4f{
    if bounce==0u&&camera.sampleIndex<4u{
        let page=camera.sampleIndex*2u;
        return vec4f(blue(id,page),blue(id,page+1u));
    }
    var seed=wang(state+camera.frameIndex*17117u);
    let a=random(&seed);
    let b=random(&seed);
    let c=random(&seed);
    let d=random(&seed);
    return vec4f(a,b,c,d);
}
fn pathRay(o:vec3f,d:vec3f,t:f32)->Ray{
    return Ray(vec4f(o,1.),vec4f(d,0.),vec4f(inverseDir(d),1.),Hit(t,0.,0.,0u));
}
fn lightPDF(dist:f32,d:vec3f)->f32{
    return 1./min(6.28318530718,45.*(1./(dist*dist))*abs(d.y));
}
@compute @workgroup_size(8,8)
fn renderGrid(@builtin(global_invocation_id) p:vec3u){
    if p.x>=camera.width||p.y>=camera.height{return;}
    let id=p.x+p.y*camera.width;
    var seed=wang(id*13131u+(camera.sampleIndex+1u)*19191u);
    let u=(f32(p.x)+random(&seed))/f32(camera.width);
    let v=(f32(p.y)+random(&seed))/f32(camera.height);
    let right=camera.right.xyz;
    let up=camera.up.xyz;
    var o=camera.eye.xyz;
    let center=o+1.2*camera.dir.xyz;
    let a=center-right+up;
    let b=center+right+up;
    let c=center-right-up;
    var d=normalize(a+u*(b-a)+v*(c-a)-o);
    if camera.eye.w>0.{
        o+=(2.*u-1.)*right+(1.-2.*v)*up;
        d=camera.dir.xyz;
    }
    var color=vec3f(0.);
    if camera.sampleIndex>0u{color=sum[id].xyz;}
    var T=vec3f(1.);
    var pdf=1.;
    var flags=1u;
    var direct:array<vec3f,3>;
    let light=vec3f(25.,25.,22.);
    let eps=0.0001;
    let invpi=0.31830988618;
    for(var depth=0u;depth<3u;depth++){
        let hit=traceGrid(pathRay(o,d,1e30),false);
        if hit.t<0.{sum[id]=vec4f(-1.);return;}
        if hit.t==1e30{color+=T*vec3f(0.7,0.7,1.2);break;}
        let inst=hit.prim>>24u;
        let k=(hit.prim&0xffffffu)*3u;
        let a0=mesh[k];
        var material=a0.data>>24u;
        if material==1u{
            var weight=1.;
            if (flags&1u)==0u{weight=1./(lightPDF(1e30,d)+pdf);}
            color+=T*weight*light;
            break;
        }
        let r=samples(id,(id<<8u)+(depth<<4u)+flags,depth);
        T*=1./pdf;
        let point=o+hit.t*d;
        let face=cross(mesh[k+1u].xyz-a0.xyz,mesh[k+2u].xyz-a0.xyz);
        var n=normalize(transformVector(inst*12u,face));
        if dot(n,d)>0.{n=-n;}
        var albedo=vec3f(1.);
        if inst==0u{
            albedo=vec3f((vec3u(a0.data)>>vec3u(16,8,0))&vec3u(255))*0.00392;
        }else if inst==66u{albedo=vec3f(1.,1.,0.);material=2u;}
        else if (inst&1u)!=0u{albedo=vec3f(0.13,0.13,0.16);material=2u;}
        if material==2u{
            d=reflect(d,n);
            T*=albedo;pdf=1.;flags=1u;
        }else{
            let brdf=albedo*invpi;
            let source=vec3f(-22.,12.,2.)+vec3f(r.x*9.-4.5,0.,r.y*5.-2.5);
            let delta=source-point;
            let dist=length(delta);
            let l=delta/dist;
            let cosL=dot(n,l);
            if cosL>0.{
                let limit=dist-2.*eps;
                let block=traceGrid(pathRay(point+l*eps,l,limit),true);
                if block.t<0.{sum[id]=vec4f(-1.);return;}
                if block.t==limit{direct[depth]=T*light*brdf*(cosL/(lightPDF(dist,l)+cosL*invpi));}
            }
            if (flags&2u)!=0u{break;}
            let radius=sqrt(1.-r.w*r.w);
            let phi=12.56637061436*r.z;
            d=normalize(n+vec3f(cos(phi)*radius,sin(phi)*radius,r.w));
            pdf=dot(n,d)*invpi;
            T*=dot(n,d)*brdf;
            flags=2u;
        }
        o=point+d*eps;
    }
    sum[id]=vec4f(color+direct[0]+direct[1]+direct[2],1.);
}
