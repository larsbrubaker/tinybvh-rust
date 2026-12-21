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

// wavefront2.cl. Reuse a strip of path and shadow records between dispatches.
struct Camera {
    eye:vec4f, dir:vec4f, right:vec4f, up:vec4f,
    width:u32,height:u32,sampleIndex:u32,firstRow:u32
}
@group(0) @binding(8) var<storage,read> mesh:array<Vertex>;
@group(0) @binding(9) var<storage,read> noise:array<u32>;
@group(0) @binding(10) var<storage,read_write> sum:array<vec4f>;
@group(0) @binding(11) var<uniform> camera:Camera;

// Evaluate the same M5 native_rsqrt model as examples/gpu2/normalize.rs.
// The one-word buffer selects the hardware reciprocal square root on Apple.
@group(0) @binding(14) var<storage,read> rsqrtTable:array<u32>;
fn timesFraction(a:i32,t:i32)->i32{
    // Split before multiplying to keep both products within 32 bits.
    return (a>>14u)*t+(((a&16383)*t)>>14u);
}
fn inverseLength(norm:f32)->f32{
    if arrayLength(&rsqrtTable)==1u || norm<1.17549435e-38f || norm>3.4028234e38f {
        return inverseSqrt(norm);
    }
    let relative=bitcast<i32>(norm)-0x3f800000;
    let key=u32(relative)&0xffffffu;
    let t=i32(key&16383u);
    let start=(key>>14u)*8u;
    let q=i32(rsqrtTable[start+3u])+timesFraction(i32(rsqrtTable[start+4u]),t);
    let r=i32(rsqrtTable[start+2u])+timesFraction(q,t);
    let y=i32(rsqrtTable[start+1u])+timesFraction(r,t);
    var result=i32(rsqrtTable[start])+(y>>16u)-((relative>>24u)<<23u);
    let frac=y&65535;
    if min(frac,65535-frac)<i32(rsqrtTable[start+7u]){
        var lo=rsqrtTable[start+5u];
        var hi=rsqrtTable[start+6u];
        while lo<hi{
            let mid=(lo+hi)>>1u;
            let word=rsqrtTable[8192u+(mid>>1u)];
            let term=(word>>((mid&1u)*16u))&65535u;
            let index=i32(term>>1u);
            if index<t{lo=mid+1u;}
            else if index>t{hi=mid;}
            else{result+=select(-1,1,(term&1u)!=0u);break;}
        }
    }
    return bitcast<f32>(result);
}

// SwiftShader's built-in sin/cos can differ from OpenCL by hundreds
// of float steps. Reduce the path sampler's [0,4*pi] range to +/-pi/4.
fn angleVector(phi:f32,depth:u32,u:f32)->vec2f{
    if arrayLength(&rsqrtTable)==1u{return vec2f(cos(phi),sin(phi));}
    // The blue-noise sampler has exactly 256 possible azimuths.
    if depth==0u && camera.sampleIndex<4u{
        let j=21824u+2u*u32(round(u*255.));
        return bitcast<vec2f>(vec2u(rsqrtTable[j],rsqrtTable[j+1u]));
    }
    let quadrant=round(phi*0.63661977236758134f);
    let a=pathFma(quadrant,-1.5707963705062866f,phi);
    let x=pathFma(quadrant,4.371138828673793e-8f,a);
    let z=rounded(x*x);
    var c=pathFma(z,-2.75573192e-7f,2.48015873e-5f);
    c=pathFma(z,c,-1.38888889e-3f);
    c=pathFma(z,c,4.16666667e-2f);
    c=pathFma(z,c,-0.5);
    c=pathFma(z,c,1.);
    var s=pathFma(z,-2.50521084e-8f,2.75573192e-6f);
    s=pathFma(z,s,-1.98412698e-4f);
    s=pathFma(z,s,8.33333333e-3f);
    s=pathFma(z,s,-0.166666667f);
    s=pathFma(x*z,s,x);
    switch u32(quadrant)&3u{
        case 1u:{return vec2f(-s,c);}
        case 2u:{return vec2f(-c,-s);}
        case 3u:{return vec2f(s,-c);}
        default:{return vec2f(c,s);}
    }
}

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
    // Some software adapters double-round integers with the top bit set.
    // Both halves are exact in binary32, leaving one rounding at the sum.
    return (f32(s>>16u)*65536.+f32(s&65535u))*2.3283064365387e-10f;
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
    var seed=wang(state+(camera.sampleIndex+1u)*17117u);
    let a=random(&seed);
    let b=random(&seed);
    let c=random(&seed);
    let d=random(&seed);
    return vec4f(a,b,c,d);
}
fn pathRay(o:vec3f,d:vec3f,t:f32)->Ray{
    return Ray(vec4f(o,1.),vec4f(d,0.),vec4f(inverseDir(d),1.),Hit(t,0.,0.,0u));
}
fn round3(v:vec3f)->vec3f{return min(v,vec3f(3.4028234e38f));}
fn fastNormalize(v:vec3f)->vec3f{return round3(v*inverseLength(fusedDot(v,v)));}
// OpenCL sqrt rounds to binary32. Some WGSL backends approximate it with
// x * inverseSqrt(x), which changes the next ray. Unpack two significand
// bits per iteration and round by comparing the remainder with the root.
fn exactSqrt(x:f32)->f32{
    if x<=0.{return 0.;}
    let bits=bitcast<u32>(x);
    let exponent=i32(bits>>23u)-127;
    if exponent< -126{return sqrt(x);}
    var digits=((bits&0x7fffffu)|0x800000u)<<(7u+(u32(exponent)&1u));
    var rem=0u;
    var root=0u;
    for(var i=0;i<24;i++){
        rem=(rem<<2u)|(digits>>30u);
        digits<<=2u;
        root<<=1u;
        let trial=(root<<1u)+1u;
        if rem>=trial{rem-=trial;root++;}
    }
    if rem>root{root++;}
    return bitcast<f32>((u32((exponent>>1u)+126)<<23u)+root);
}
fn lightPDF(dist:f32,d:vec3f)->f32{
    return quotient(1.,min(6.28318530718,rounded(45.*quotient(1.,dist*dist))*abs(d.y)));
}
struct PathState { T:vec4f, O:vec4f, D:vec4f, hit:Hit }
fn generate(p:vec3u)->PathState{
    let id=p.x+p.y*camera.width;
    var seed=wang(id*13131u+(camera.sampleIndex+1u)*19191u);
    let u=quotient(f32(p.x)+random(&seed),f32(camera.width));
    let v=quotient(f32(p.y)+random(&seed),f32(camera.height));
    let right=camera.right.xyz;
    let up=camera.up.xyz;
    var o=camera.eye.xyz;
    // Round the three corners independently as in UpdateCamera, even when
    // the compiler can cancel the eye translation in the corner differences.
    let cap=vec3f(3.4028234e38f);
    let center=o+1.2*camera.dir.xyz;
    let a=min(center-right+up,cap);
    let b=min(center+right+up,cap);
    let c=min(center-right-up,cap);
    let plane=min(a+min(u*(b-a),cap),cap)+min(v*(c-a),cap);
    let ray=min(plane,cap)-o;
    let length2=fusedDot(ray,ray);
    var d=ray*inverseLength(length2);
    if camera.eye.w>0.{
        o+=(2.*u-1.)*right+(1.-2.*v)*up;
        d=camera.dir.xyz;
    }
    return PathState(vec4f(1.),vec4f(o,bitcast<f32>((id<<8u)+1u)),vec4f(d,1e30),Hit(1e30,0.,0.,0u));
}
@group(0) @binding(12) var<storage,read_write> paths:array<PathState>;
@compute @workgroup_size(8,8)
fn generatePaths(@builtin(global_invocation_id) p:vec3u){
    let row=p.y+camera.firstRow;
    if p.x>=camera.width||row>=camera.height{return;}
    paths[p.x+p.y*camera.width]=generate(vec3u(p.x,row,0u));
}
@compute @workgroup_size(8,8)
fn extendPaths(@builtin(global_invocation_id) p:vec3u){
    if p.x>=camera.width||p.y+camera.firstRow>=camera.height{return;}
    let slot=p.x+p.y*camera.width;
    let path=paths[slot];
    if path.D.w==0.{return;}
    paths[slot].hit=traceGrid(pathRay(path.O.xyz,path.D.xyz,path.D.w),false);
}

struct Potential { T:vec4f, O:vec4f, D:vec4f }
@group(0) @binding(13) var<storage,read_write> shadows:array<Potential>;

// The strip slot remains stable through all bounces. A zero distance
// deactivates a path. Each depth owns one possible shadow per pixel.
@compute @workgroup_size(8,8)
fn shadePaths(@builtin(global_invocation_id) p:vec3u){
    if p.x>=camera.width||p.y+camera.firstRow>=camera.height{return;}
    let slot=p.x+p.y*camera.width;
    let path=paths[slot];
    if path.D.w==0.{return;}
    paths[slot].D.w=0.;
    let state=bitcast<u32>(path.O.w);
    let id=slot+camera.firstRow*camera.width;
    let depth=(state>>4u)&15u;
    var flags=state&15u;
    let o=path.O.xyz;
    var d=path.D.xyz;
    var T=path.T.xyz;
    var pdf=path.T.w;
    let hit=path.hit;
    if hit.t<0.{sum[id]=vec4f(-1.);return;}
    if hit.t==1e30{
        sum[id]+=vec4f(round3(T*vec3f(0.7,0.7,1.2)),1.);
        return;
    }
    let light=vec3f(25.,25.,22.);
    let eps=0.0001;
    let invpi=0.31830988618;
    let inst=hit.prim>>24u;
    let k=(hit.prim&0xffffffu)*3u;
    let a0=mesh[k];
    var material=a0.data>>24u;
    if material==1u{
        var weight=1.;
        if (flags&1u)==0u{weight=1./(lightPDF(1e30,d)+pdf);}
        sum[id]+=vec4f(T*weight*light,1.);
        return;
    }
    let r=samples(id,(id<<8u)+(depth<<4u)+flags,depth);
    T=round3(T*quotient(1.,pdf));
    let point=round3(o+round3(hit.t*d));
    let face=fusedCross(mesh[k+1u].xyz-a0.xyz,mesh[k+2u].xyz-a0.xyz);
    var n=fastNormalize(transformVector(inst*12u,face));
    if fusedDot(n,d)>0.{n=-n;}
    var albedo=vec3f(1.);
    if inst==0u{
        albedo=vec3f((vec3u(a0.data)>>vec3u(16,8,0))&vec3u(255))*0.00392;
    }else if inst==66u{albedo=vec3f(1.,1.,0.);material=2u;}
    else if (inst&1u)!=0u{albedo=vec3f(0.13,0.13,0.16);material=2u;}
    if material==2u{
        d=round3(d-round3(2.*n*fusedDot(n,d)));
        T*=albedo;pdf=1.;flags=1u;
    }else{
        let brdf=albedo*invpi;
        let jitter=round3(vec3f(rounded(r.x*9.)-4.5,0.,rounded(r.y*5.)-2.5));
        let source=round3(vec3f(-22.,12.,2.)+jitter);
        let delta=round3(source-point);
        let dist=exactSqrt(fusedDot(delta,delta));
        let l=round3(delta*quotient(1.,dist));
        let cosL=fusedDot(n,l);
        if cosL>0.{
            let limit=dist-2.*eps;
            let factor=quotient(cosL,lightPDF(dist,l)+rounded(cosL*invpi));
            let contribution=round3(round3(round3(T*light)*brdf)*factor);
            shadows[3u*slot+depth]=Potential(vec4f(contribution,0.),
                vec4f(point+round3(l*eps),bitcast<f32>(id)),vec4f(l,limit));
        }
        if (flags&2u)!=0u{return;}
        let radius=exactSqrt(1.-rounded(r.w*r.w));
        let phi=12.56637061436*r.z;
        d=fastNormalize(n+round3(vec3f(angleVector(phi,depth,r.z)*radius,r.w)));
        pdf=fusedDot(n,d)*invpi;
        T*=round3(fusedDot(n,d)*brdf);
        flags=2u;
    }
    let word=(id<<8u)+((depth+1u)<<4u)+flags;
    paths[slot].T=vec4f(T,pdf);
    paths[slot].O=vec4f(point+round3(d*eps),bitcast<f32>(word));
    paths[slot].D=vec4f(d,1e30);
}

// Connect pops the last generated shadow first. One invocation per pixel
// preserves that order and removes concurrent writes to the accumulator.
@compute @workgroup_size(8,8)
fn connectPaths(@builtin(global_invocation_id) p:vec3u){
    if p.x>=camera.width||p.y+camera.firstRow>=camera.height{return;}
    let slot=p.x+p.y*camera.width;
    let id=slot+camera.firstRow*camera.width;
    var color=sum[id];
    for(var i=3u;i>0u;i--){
        let shadow=shadows[3u*slot+i-1u];
        if shadow.D.w<=0.{continue;}
        let block=traceGrid(pathRay(shadow.O.xyz,shadow.D.xyz,shadow.D.w),true);
        if block.t<0.{sum[id]=vec4f(-1.);return;}
        if block.t==shadow.D.w{color+=shadow.T;}
    }
    sum[id]=color;
}
