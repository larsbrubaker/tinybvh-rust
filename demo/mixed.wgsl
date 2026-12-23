// Descriptor-based traverse_tlas.cl. The binary BLAS nodes follow the
// TLAS in binding 0. Binding 3 holds their base, the opacity map base,
// eight words per BLASDesc, then the opacity words. See scene/src/mixed.rs.
fn traceBinaryAt(ray:Ray,shadow:bool,desc:u32,steps:ptr<function,u32>)->Hit{
    let nodeOffset=boxes[0]+boxes[desc];
    let triOffset=boxes[desc+2u];
    let opmap=boxes[desc+4u];
    let origin=ray.origin.xyz;
    let d=ray.direction.xyz;
    let inv=ray.inv.xyz;
    let offset=origin*(-inv);
    var hit=Hit(ray.hit.t,0.,0.,0u);
    var stack:array<u32,32>;
    var sp=0u;
    var index=0u;
    loop {
        *steps+=1u;
        if (index & 0x80000000u)!=0u{
            let n=(index>>24u)&127u;
            for(var i=0u;i<n;i++){
                let j=(triOffset+(index & 0xffffffu)+i)*3u;
                let a=vertices[j];
                let e1=vertices[j+1u].xyz;
                let e2=vertices[j+2u].xyz;
                let h=triangle(origin,d,a.xyz,e1,e2,a.data,hit,false);
                if h.t<hit.t {
                    if opmap!=0x99999999u {
                        let row=u32((h.u+h.v)*32.);
                        let diag=u32((1.-h.u)*32.);
                        let bit=row*row+u32(h.v*32.)+diag-(31u-row);
                        let word=boxes[boxes[1]+opmap+32u*a.data+(bit>>5u)];
                        if (word&(1u<<(bit&31u)))==0u {continue;}
                    }
                    hit=h;
                    if shadow{return hit;}
                }
            }
        }else{
            let node=nodes[nodeOffset+index];
            let a=slab(node.lo0,node.hi0,inv,offset,hit.t);
            let b=slab(node.lo1,node.hi1,inv,offset,hit.t);
            if a>=0.&&b>=0.{
                if sp>=32u{return Hit(-1.,0.,0.,0u);}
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
    return hit;
}
fn traceMixed(ray:Ray,shadow:bool,steps:ptr<function,u32>)->Hit{
    var hit=ray.hit;
    var stack:array<u32,32>;
    var sp=0u;
    var index=0u;
    loop {
        *steps+=1u;
        if (index & 0x80000000u)!=0u{
            let first=index&0xffffffu;
            let count=(index>>24u)&127u;
            for(var j=0u;j<count;j++){
                let id=order[first+j];
                let base=id*12u+4u;
                let o=transformPoint(base,ray.origin.xyz);
                let d=transformVector(base,ray.direction.xyz);
                let local=Ray(vec4f(o,1.),vec4f(d,0.),vec4f(inverseDir(d),1.),Hit(hit.t,0.,0.,0u));
                let desc=2u+bitcast<u32>(instances[base+4u].w)*8u;
                var h:Hit;
                // traverse_tlas.cl counts the TLAS and binary BLAS steps.
                // The compressed kernel has no step counter.
                if boxes[desc+7u]==4u {
                    h=traceWideAt(local,shadow,boxes[desc+5u],boxes[desc+6u]);
                } else {
                    h=traceBinaryAt(local,shadow,desc,steps);
                }
                if h.t<hit.t{
                    hit=h;
                    // Upstream adds the shifted instance index with u32 wrapping.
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
fn checkMixed(@builtin(global_invocation_id) id:vec3u){
    if id.x>=arrayLength(&rays){return;}
    var ray=rays[id.x];
    var steps=0u;
    var ignored=0u;
    let h=traceMixed(ray,false,&steps);
    ray.hit.t=ray.direction.w;
    let shadow=traceMixed(ray,true,&ignored);
    rays[id.x].hit=h;
    rays[id.x].inv.w=bitcast<f32>(select(0u,1u,shadow.t<ray.hit.t));
    rays[id.x].direction.w=bitcast<f32>(steps);
}
