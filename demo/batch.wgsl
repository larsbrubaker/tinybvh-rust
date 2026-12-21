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
// Device division may differ from correctly rounded f32. Divide the
// significands using integer remainders, then round to nearest, ties to even.
// This example has normal nonzero determinants and normal reciprocals.
fn reciprocal(x:f32)->f32{
    let bits=bitcast<u32>(x);
    let exponent=(bits>>23u)&255u;
    if exponent==0u||exponent>=253u{return 1./x;}
    let divisor=(bits&0x7fffffu)|0x800000u;
    var rem=0x800000u;
    var q=0u;
    for(var i=0u;i<25u;i++){
        q<<=1u;
        if rem>=divisor{rem-=divisor;q++;}
        rem<<=1u;
    }
    if rem>divisor||(rem==divisor&&(q&1u)!=0u){q++;}
    let magnitude=((253u-exponent)<<23u)+(q-0x800000u);
    return bitcast<f32>((bits&0x80000000u)|magnitude);
}

fn slab(lo:vec3f,hi:vec3f,inv:vec3f,offset:vec3f,limit:f32)->f32{
    let a=fma(lo,inv,offset);
    let b=fma(hi,inv,offset);
    let l=min(a,b);
    let h=max(a,b);
    let t=max(max(max(l.x,l.y),l.z),0.0);
    let end=min(min(min(h.x,h.y),h.z),limit);
    return select(-1.0,t,t<=end);
}

fn triangle(origin:vec3f,d:vec3f,a:vec3f,e1:vec3f,e2:vec3f,prim:u32,hit:Hit)->Hit{
    let h=cross3(d,e2);
    let det=dot3(e1,h);
    if det==0.{return hit;}
    let f=reciprocal(det);
    let s=origin-a;
    let u=f*dot3(s,h);
    let q=cross3(s,e1);
    let v=f*dot3(d,q);
    if u<0.||v<0.||u+v>1.{return hit;}
    let t=f*dot3(e2,q);
    if t>0.&&t<hit.t{return Hit(t,u,v,prim);}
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
                hit=triangle(origin,d,a.xyz,e1,e2,a.data,hit);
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
            hit=triangle(origin,ray.direction.xyz,a,xyz(base+3u)-a,xyz(base+6u)-a,boxes[base+12u],hit);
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
