// TinyBVH traverse_bvh2.cl, batch_nearest, without opacity maps.
// Keep child references and primitive numbers as u32, including subnormal bit patterns.
struct Node {
    lo0:vec3f, left:u32, hi0:vec3f, right:u32,
    lo1:vec3f, count:u32, hi1:vec3f, first:u32,
}
struct Vertex { xyz:vec3f, data:u32 }
struct Hit { t:f32, u:f32, v:f32, prim:u32 }
struct Ray { origin:vec4f, direction:vec4f, inv:vec4f, hit:Hit }
@group(0) @binding(0) var<storage, read> nodes:array<Node>;
@group(0) @binding(1) var<storage, read> vertices:array<Vertex>;
@group(0) @binding(2) var<storage, read_write> rays:array<Ray>;

// Keep the same scalar order and intermediate roundings as the host.
// All expressions here are finite for the fixed minimal example.
fn rounded(x:f32)->f32 {return min(x,3.4028234e38f);}
fn dot3(a:vec3f,b:vec3f)->f32{
    let xy=rounded(rounded(a.x*b.x)+rounded(a.y*b.y));
    return rounded(xy+rounded(a.z*b.z));
}
fn cross3(a:vec3f,b:vec3f)->vec3f{
    let p=min(a.yzx*b.zxy,vec3f(3.4028234e38f));
    let q=min(a.zxy*b.yzx,vec3f(3.4028234e38f));
    return p-q;
}
// Match the host's single f32 division for both reciprocal determinants
// and transformed planes. The demo's nonzero inputs and quotients are
// normal. Round the quotient to nearest, ties to even, using the remainder.
fn quotient(x:f32,y:f32)->f32{
    let a=bitcast<u32>(x);
    let b=bitcast<u32>(y);
    let ea=(a>>23u)&255u;
    let eb=(b>>23u)&255u;
    var rem=(a&0x7fffffu)|0x800000u;
    let divisor=(b&0x7fffffu)|0x800000u;
    var e=i32(ea)-i32(eb)+127;
    if rem<divisor{rem<<=1u;e--;}
    if ea==0u||eb==0u||e<1||e>=255{return x/y;}
    var q=0u;
    for(var i=0u;i<24u;i++){
        q<<=1u;
        if rem>=divisor{rem-=divisor;q++;}
        rem<<=1u;
    }
    if rem>divisor||(rem==divisor&&(q&1u)!=0u){q++;}
    let magnitude=(u32(e)<<23u)+(q-0x800000u);
    return bitcast<f32>(((a^b)&0x80000000u)|magnitude);
}

// WGSL permits fma to round twice. Linux SwiftShader does so even when
// the host CPU supports FMA. For the normal-range gpu2 inputs, recover
// the exact product error with a Dekker split and the sum error with
// TwoSum. Keep the residual when the correction lands on a halfway case.
override portableFma:bool=false;
fn highPart(x:f32)->f32{
    let t=rounded(4097.*x);
    return rounded(t-rounded(t-x));
}
fn sumError(a:f32,b:f32,s:f32)->f32{
    let v=rounded(s-a);
    return rounded(rounded(a-rounded(s-v))+rounded(b-v));
}
fn pathFma(a:f32,b:f32,c:f32)->f32{
    if !portableFma{return fma(a,b,c);}
    let p=rounded(a*b);
    let ah=highPart(a);
    let al=rounded(a-ah);
    let bh=highPart(b);
    let bl=rounded(b-bh);
    let d=rounded(rounded(ah*bh)-p);
    let e=rounded(d+rounded(al*bh));
    let f=rounded(e+rounded(ah*bl));
    let pe=rounded(f+rounded(al*bl));
    let s=rounded(p+c);
    let se=sumError(p,c,s);
    let correction=rounded(pe+se);
    let result=rounded(s+correction);
    let residual=sumError(pe,se,correction);
    let delta=sumError(s,correction,result);
    let adjacent=rounded(result+2.*delta);
    let toward=(residual>0.)==(delta>0.);
    return select(result,adjacent,(residual!=0.) & toward & (adjacent-result==2.*delta));
}
fn pathFma3(a:vec3f,b:vec3f,c:vec3f)->vec3f{
    return vec3f(pathFma(a.x,b.x,c.x),pathFma(a.y,b.y,c.y),pathFma(a.z,b.z,c.z));
}

fn slab(lo:vec3f,hi:vec3f,inv:vec3f,offset:vec3f,limit:f32)->f32{
    let a=pathFma3(lo,inv,offset);
    let b=pathFma3(hi,inv,offset);
    let l=min(a,b);
    let h=max(a,b);
    let t=max(max(max(l.x,l.y),l.z),0.0);
    let end=min(min(min(h.x,h.y),h.z),limit);
    return select(-1.0,t,t<=end);
}

fn triangle(origin:vec3f,d:vec3f,a:vec3f,e1:vec3f,e2:vec3f,prim:u32,hit:Hit,includeOrigin:bool)->Hit{
    let h=cross3(d,e2);
    let det=dot3(e1,h);
    if det==0.{return hit;}
    let f=quotient(1.,det);
    let s=origin-a;
    let u=f*dot3(s,h);
    let q=cross3(s,e1);
    let v=f*dot3(d,q);
    if u<0.||v<0.||u+v>1.{return hit;}
    let t=f*dot3(e2,q);
    if (t>0.||(includeOrigin&&t==0.))&&t<hit.t{return Hit(t,u,v,prim);}
    return hit;
}

@compute @workgroup_size(64)
fn batch_nearest(@builtin(global_invocation_id) id:vec3u){
    if id.x>=arrayLength(&rays){return;}
    let ray=rays[id.x];
    let origin=ray.origin.xyz;
    let d=ray.direction.xyz;
    let inv=ray.inv.xyz;
    let offset=origin*(-inv);
    var hit=Hit(ray.hit.t,0.,0.,0u);
    var stack:array<u32,32>;
    var sp=0u;
    var index=0u;
    loop {
        if (index & 0x80000000u)!=0u{
            let n=(index>>24u)&127u;
            for(var i=0u;i<n;i++){
                let j=((index & 0xffffffu)+i)*3u;
                let a=vertices[j];
                let e1=vertices[j+1u].xyz;
                let e2=vertices[j+2u].xyz;
                hit=triangle(origin,d,a.xyz,e1,e2,a.data,hit,false);
            }
        }else{
            let node=nodes[index];
            let a=slab(node.lo0,node.hi0,inv,offset,hit.t);
            let b=slab(node.lo1,node.hi1,inv,offset,hit.t);
            if a>=0.&&b>=0.{
                if sp>=32u{rays[id.x].hit=Hit(-1.,0.,0.,0u);return;}
                stack[sp]=select(node.right,node.left,b<a);
                sp++;
                index=select(node.left,node.right,b<a);
                continue;
            }
            if a>=0.{index=node.left;continue;}
            if b>=0.{index=node.right;continue;}
        }
        if sp==0u{break;}
        sp--;
        index=stack[sp];
    }
    rays[id.x].hit=hit;
}

// Portable traversal of BVH4_AMD_HW. Decode BOX32 IDs and bounds from
// the original layout, without relying on AMD-specific instructions.
@group(0) @binding(3) var<storage, read> boxes:array<u32>;
fn xyz(word:u32)->vec3f{
    return bitcast<vec3f>(vec3u(boxes[word],boxes[word+1u],boxes[word+2u]));
}
@compute @workgroup_size(64)
fn batch_box32(@builtin(global_invocation_id) id:vec3u){
    if id.x>=arrayLength(&rays){return;}
    let ray=rays[id.x];
    let origin=ray.origin.xyz;
    let inv=ray.inv.xyz;
    let offset=origin*(-inv);
    var hit=Hit(ray.hit.t,0.,0.,0u);
    var stack:array<u32,64>;
    stack[0]=5u;
    var sp=1u;
    while sp>0u{
        sp--;
        let ptr=stack[sp];
        let base=(ptr & ~7u)*2u;
        if (ptr & 7u)==0u{
            let a=xyz(base);
            hit=triangle(origin,ray.direction.xyz,a,xyz(base+3u)-a,xyz(base+6u)-a,boxes[base+12u],hit,false);
        }else{
            for(var i=0u;i<4u;i++){
                let child=boxes[base+i];
                if child==0xffffffffu{continue;}
                let bounds=base+4u+i*6u;
                if slab(xyz(bounds),xyz(bounds+3u),inv,offset,hit.t)<0.{continue;}
                if sp>=64u{rays[id.x].hit=Hit(-1.,0.,0.,0u);return;}
                stack[sp]=child;
                sp++;
            }
        }
    }
    rays[id.x].hit=hit;
}

// BVH8_CWBVH: five blocks per node. Keep exponent bytes, child masks,
// references and primitive IDs as integers, including subnormal patterns.
@group(0) @binding(4) var<storage, read> wide:array<vec4u>;
@group(0) @binding(5) var<storage, read> tris:array<vec4u>;
override stride:u32=3u;

fn byteAt(base:u32,i:u32)->u32{
    return (wide[base+i/16u][(i/4u)%4u]>>((i%4u)*8u))&255u;
}

// OpenCL's compressed tree uses QUNPACK_BITTRICK and fused vector builtins.
// Keep C++ host arithmetic for the standalone batches and the probe panel.
override openCl:bool=false;
fn fusedDot(a:vec3f,b:vec3f)->f32{
    return pathFma(a.z,b.z,pathFma(a.y,b.y,rounded(a.x*b.x)));
}
fn fusedCross(a:vec3f,b:vec3f)->vec3f{
    return pathFma3(a.yzx,b.zxy,-min(a.zxy*b.yzx,vec3f(3.4028234e38f)));
}
fn edgeHit(o:vec3f,d:vec3f,a:vec3f,e1:vec3f,e2:vec3f,id:u32,hit:Hit)->Hit{
    let r=fusedCross(d,e1);
    let det=fusedDot(e2,r);
    if det==0.{return hit;}
    let f=quotient(1.,det);
    let s=o-a;
    let u=rounded(f*fusedDot(s,r));
    let q=fusedCross(s,e2);
    let v=rounded(f*fusedDot(d,q));
    if u<0.||v<0.||u+v>1.{return hit;}
    let t=f*fusedDot(e1,q);
    if t>0.&&t<hit.t{return Hit(t,u,v,id);}
    return hit;
}
fn boundsAt(base:u32,i:u32,scale:vec3f,offset:vec3f)->vec3f{
    let bytes=vec3u(byteAt(base,i),byteAt(base,i+8u),byteAt(base,i+16u));
    var q=vec3f(bytes);
    if openCl{q=bitcast<vec3f>((bytes<<vec3u(15))|vec3u(0x3f800000u));}
    return min(q*scale,vec3f(3.4028234e38f))+offset;
}

fn wideTriangle(j:u32,o:vec3f,d:vec3f,hit:Hit)->Hit{
    let a=bitcast<vec4f>(tris[j]);
    let b=bitcast<vec4f>(tris[j+1u]);
    let c=bitcast<vec4f>(tris[j+2u]);
    if stride==3u{
        if openCl{return edgeHit(o,d,c.xyz,a.xyz,b.xyz,tris[j+2u].w,hit);}
        return triangle(o,d,c.xyz,b.xyz,a.xyz,tris[j+2u].w,hit,true);
    }
    let denom=dot3(c.xyz,d);
    if denom==0.{return hit;}
    let s=-(dot3(c.xyz,o)+c.w);
    // The compressed OpenCL kernel tests the scaled limit before division.
    if openCl&&!(s*denom>0.&&abs(s)<hit.t*abs(denom)){return hit;}
    let t=quotient(s,denom);
    if !openCl&&!(t>0.&&t<hit.t){return hit;}
    let p=o+min(t*d,vec3f(3.4028234e38f));
    let u=dot3(a.xyz,p)+a.w;
    let v=dot3(b.xyz,p)+b.w;
    // The C++ host accepts the hypotenuse, traverse_cwbvh.cl excludes it.
    if u>=0.&&v>=0.&&select(u+v<=1.,u+v<1.,openCl){return Hit(t,u,v,tris[j+3u].w);}
    return hit;
}

@compute @workgroup_size(64)
fn batch_wide(@builtin(global_invocation_id) id:vec3u){
    let n=arrayLength(&rays);
    if id.x>=n{return;}
    let shadow=id.x>=n/2u;
    let ray=rays[id.x];
    var hit=traceWide(ray,shadow);
    if shadow&&hit.t>=0.{hit.t=select(0.,1.,hit.t<ray.hit.t);}
    rays[id.x].hit=hit;
}

fn traceWide(ray:Ray,shadow:bool)->Hit{
    return traceWideAt(ray,shadow,0u,0u);
}

// BLASDesc offsets count nodes and triangles. Child references are
// relative to this BLAS, with triangle references already in float4 rows.
fn traceWideAt(ray:Ray,shadow:bool,nodeBase:u32,triBase:u32)->Hit{
    let o=ray.origin.xyz;
    let d=ray.direction.xyz;
    let inv=ray.inv.xyz;
    let oct=select(4u,0u,d.x<0.)|select(2u,0u,d.y<0.)|select(1u,0u,d.z<0.);
    var hit=ray.hit;
    var stack:array<u32,64>;
    stack[0]=0u;
    var sp=1u;
    while sp>0u{
        sp--;
        let base=(nodeBase+stack[sp])*5u;
        let head=wide[base];
        let refs=wide[base+1u].xy;
        let mask=head.w>>24u;
        let expBytes=(vec3u(head.w)>>vec3u(0,8,16))&vec3u(255);
        var scale=bitcast<vec3f>(expBytes<<vec3u(23))*inv;
        var offset=-(o-bitcast<vec3f>(head.xyz))*inv;
        if openCl{
            scale*=256.;
            offset=min(offset,vec3f(3.4028234e38f))-scale;
        }
        var hits=0u;
        for(var s=0u;s<8u;s++){
            let descriptor=byteAt(base,24u+s);
            if descriptor==0u{continue;}
            let a=boundsAt(base,32u+s,scale,offset);
            let b=boundsAt(base,56u+s,scale,offset);
            let lo=min(a,b);
            let hi=max(a,b);
            if max(max(lo.x,lo.y),max(lo.z,0.))<=min(min(hi.x,hi.y),min(hi.z,hit.t)){
                let bit=select(descriptor&31u,24u+(s^oct),(mask&(1u<<s))!=0u);
                hits|=(descriptor>>5u)<<bit;
            }
        }
        // Interior nodes occupy the high byte. Push low priorities first.
        var inner=hits>>24u;
        while inner!=0u{
            let slot=firstTrailingBit(inner)^oct;
            inner&=inner-1u;
            if sp>=64u{return Hit(-1.,0.,0.,0u);}
            stack[sp]=refs.x+countOneBits(mask&((1u<<slot)-1u));
            sp++;
        }
        hits&=0xffffffu;
        while hits!=0u{
            let i=firstLeadingBit(hits);
            hits^=1u<<i;
            // traverse_tlas.cl uses four rows per descriptor offset even for 3-row edges.
            hit=wideTriangle(triBase*4u+refs.y+stride*i,o,d,hit);
            if shadow&&hit.t<ray.hit.t{return hit;}
        }
    }
    return hit;
}
