// hairviewer.cl and rocap.cl. WASM prepares the ray-independent control
// points, midpoint velocity, inverse velocity length and capsule step.
struct Curve {a:vec4f,b:vec4f,c:vec4f,d:vec4f}
struct Segment {curve:Curve,base:vec4f,step:vec4f}
struct Camera {eye:vec4f,a:vec4f,b:vec4f,c:vec4f,parallel:vec4f,size:vec4u}
override captureFields:bool=false;
@group(0) @binding(6) var<storage,read> order:array<u32>;
@group(0) @binding(7) var<storage,read> ranges:array<vec2u>;
@group(0) @binding(8) var<storage,read> segments:array<Segment>;
@group(0) @binding(9) var<uniform> camera:Camera;
@group(0) @binding(10) var<storage,read_write> records:array<u32>;

fn round4(v:vec4f)->vec4f{return min(v,vec4f(3.4028234e38f));}
fn round3(v:vec3f)->vec3f{return min(v,vec3f(3.4028234e38f));}
fn reciprocal(x:f32)->f32{
    let bits=bitcast<u32>(x);
    let e=i32((bits>>23u)&255u);
    if e==0||e>=253{return 1./x;}
    let m=interpolateTable(0u,8192u,bits&0x7fffffu);
    return bitcast<f32>(u32(m+((127-e)<<23u))|(bits&0x80000000u));
}

// Compare x * midpoint^2 to 1 using the high word of the exact
// 24-by-25-by-25 bit product. A midpoint has an odd significand.
fn highWord(a:u32,b:u32)->u32{
    let al=a&65535u;let bl=b&65535u;
    let ah=a>>16u;let bh=b>>16u;
    let t=ah*bl+((al*bl)>>16u);
    return ah*bh+(t>>16u)+(((t&65535u)+al*bh)>>16u);
}
fn above(x:u32,y:u32)->bool{
    let m=((y&0x7fffffu)<<1u)|0x1000001u;
    let n=(x&0x7fffffu)|0x800000u;
    let h=highWord(m,m);
    let mid=highWord(m*m,n);
    let top=highWord(h,n)+select(0u,1u,h*n+mid<mid);
    let shift=388u-(x>>23u)-2u*(y>>23u);
    return top>=(1u<<shift);
}
fn rsq(x:f32)->f32{
    if x<=0.{return inverseSqrt(x);}
    let bits=bitcast<u32>(x);
    var y=bitcast<u32>(quotient(1.,exactSqrt(x)));
    for(var i=0;i<2;i++){
        if above(bits,y-1u){y--;}
        else if !above(bits,y){y++;}
        else{break;}
    }
    return bitcast<f32>(y);
}
fn unit(v:vec3f)->vec3f{return round3(v*rsq(fusedDot(v,v)));}
fn pos(p:Curve,u:f32)->vec4f{
    let uu=rounded(u*u);
    let u3=rounded(rounded((1./6.)*uu)*u);
    let a=round4(p.a+round4((u3+0.5*(u-uu))*p.b));
    let b=round4(a+round4((uu-4.*u3)*p.c));
    return round4(b+round4(u3*p.d));
}
fn velocity(p:Curve,u:f32)->vec4f{
    let v=1.-u;
    let a=round4(rounded(0.5*v*v)*p.b);
    let b=round4(rounded(2.*v*u)*p.c);
    return round4(round4(a+b)+round4(rounded(0.5*u*u)*p.d));
}
fn value(q:vec4f,u:f32)->f32{
    return rounded(q.x+rounded(u*rounded(q.y+rounded(u*rounded(q.z+rounded(q.w*u))))));
}
fn slope(q:vec4f,u:f32)->f32{
    return rounded(q.y+rounded(u*rounded(2.*q.z+rounded(rounded(3.*u)*q.w))));
}
fn root(q:vec4f,start:f32)->f32{
    let f0=value(q,start);
    var f1=slope(q,start);
    let convex=2.*q.z+rounded(rounded(6.*start)*q.w)>0.;
    var inflection=quotient(rounded((-1./3.)*q.z),q.w);
    let consistent=inflection<start||inflection>1.;
    if convex&&f1<0.{
        let next=start-quotient(f0,f1);
        if consistent||next<inflection{return next;}
    }else if consistent{
        if convex{return 1.;}
        inflection=1.;
    }
    let fi=value(q,inflection);
    var l=start;var r=inflection;var fl=f0;var fr=fi;
    if !(fi<0.){
        if consistent{return 1.;}
        if !convex{
            f1=q.y+rounded(q.z*inflection);
            if f1>0.{return 1.;}
            return inflection-quotient(fi,f1);
        }
        fr=value(q,1.);
        if fr>0.{return 1.;}
        l=inflection;r=1.;fl=fi;
    }
    r-=quotient(fr,slope(q,r));
    fr=value(q,r);
    return quotient(rounded(fr*l)-rounded(fl*r),fr-fl);
}
fn tighten(p:Curve,s:vec4f,start:f32)->f32{
    let nn=rounded(s.x*s.x)+rounded(s.y*s.y);
    if nn<=s.w*s.w{return start;}
    let n=round3(vec3f(s.xy,0.)*rsq(nn));
    let a=fusedDot(p.a.xyz,n)-p.a.w;
    let b=fusedDot(p.b.xyz,n)-p.b.w;
    let c=fusedDot(p.c.xyz,n)-p.c.w;
    let d=fusedDot(p.d.xyz,n)-p.d.w;
    return root(vec4f(a,0.5*b,c-0.5*b,rounded(rounded(b-4.*c)+d)*(1./6.)),start);
}
fn capsule(p:vec4f,q:vec4f,limit:f32)->vec2f{
    let a=round4(q-p);
    let ae=rounded(a.w*a.w)-pathFma(a.y,a.y,rounded(a.x*a.x));
    let e=rounded(a.z*a.z)-ae;
    let f=pathFma(a.y,p.y,rounded(a.x*p.x))-rounded(p.w*a.w);
    let g=pathFma(p.y,p.y,rounded(p.x*p.x))-rounded(p.w*p.w);
    let disc=quotient(rounded(f*f)+rounded(g*ae),e);
    if disc<0.{return vec2f(0.);}
    let s=rounded(a.z*exactSqrt(disc));
    var u0=quotient(f+s,ae);var u1=quotient(f-s,ae);
    if u0*a.w< -p.w{u0=1.-u0;}
    if u1*a.w< -p.w{u1=1.-u1;}
    let u=clamp(select(u0,u1,(a.z>=0.)!=(u1>u0)),0.,1.);
    let det=rounded(u*(rounded(u*ae)-2.*f))-g;
    if det<0.{return vec2f(0.);}
    let t=rounded(a.z*u)-exactSqrt(det)+p.z;
    return select(vec2f(0.),vec2f(t,u),t>0.&&t<=limit);
}
fn minimum(q:vec4f)->f32{
    let a=q.y;
    let b=2.*q.z-a;
    let c=2.*q.z+b-q.w;
    var det=rounded(b*b)+rounded(a*c);
    if det<=0.{return -1.;}
    det=exactSqrt(det);
    if a<0.{det=-det;}
    if a==0.{det=-b;}else if c==0.{det=b;}
    let first=select(quotient(-a,b+det),quotient(b-det,c),b*det<=0.);
    if det>0.{return first;}
    return quotient(-a,first*c);
}
fn project(x:f32,y:vec3f,d:vec3f,p:vec4f)->vec4f{
    return vec4f(x,fusedDot(y,p.xyz),fusedDot(d,p.xyz),p.w);
}
fn segment(rayO:vec3f,d:vec3f,seg:Segment,limit:f32)->vec2f{
    var c=seg.curve;
    c.a=vec4f(c.a.xyz-rayO,c.a.w);
    var n=round3(fusedCross(d,seg.base.xyz)*seg.base.w);
    let len=exactSqrt(fusedDot(n,n));
    if len<0.001{
        let signZ=select(-1.,1.,d.z>=0.);
        let a=quotient(1.,signZ+d.z);
        n=vec3f(rounded(rounded(a*d.x)*d.x)-signZ,rounded(a*d.x)*d.y,d.x);
    }else{n=round3(n*quotient(1.,len));}
    if fusedDot(pos(c,0.5).xyz,n)<0.{n=-n;}
    let x=vec4f(fusedDot(n,c.a.xyz),fusedDot(n,c.b.xyz),fusedDot(n,c.c.xyz),fusedDot(n,c.d.xyz));
    let q=x-vec4f(c.a.w,c.b.w,c.c.w,c.d.w);
    let scalar=Curve(vec4f(q.x),vec4f(q.y),vec4f(q.z),vec4f(q.w));
    if q.x>=0.&&pos(scalar,1.).x>=0.{
        let t=minimum(q);
        if t<0.||t>1.||pos(scalar,t).x>=0.{return vec2f(0.);}
    }
    let y=fusedCross(d,n);
    let p=Curve(project(x.x,y,d,c.a),project(x.y,y,d,c.b),project(x.z,y,d,c.c),project(x.w,y,d,c.d));
    let h=seg.step.x;
    var end=0.;var b=p.a;
    var best=vec2f(0.);var far=limit;
    for(var i=0;i<512;i++){
        var start=end;var a=b;
        let next=tighten(p,a,start);
        if next>start{
            if next>=1.{break;}
            start=min(next,1.-h);
            a=pos(p,start);
        }
        end=min(1.,start+h);
        b=pos(p,end);
        let hit=capsule(a,b,far);
        if hit.x>0.{
            far=hit.x;
            best=vec2f(far,rounded(start*(1.-hit.y))+rounded(end*hit.y));
        }
        if end>=1.{break;}
    }
    return best;
}
fn tune(seg:Segment,point:vec3f,start:f32)->f32{
    var u=start;var f=0.;var h=0.;
    for(var i=0;i<4;i++){
        let next=u+h;
        let p=pos(seg.curve,next);
        let v=velocity(seg.curve,next);
        let error=fusedDot(point-p.xyz,v.xyz)+rounded(p.w*v.w);
        if h==0.{
            h=0.1*seg.step.x;
            if error<0.{h=-h;}
        }else if (error>0.)!=(f>0.){
            return clamp(quotient(rounded(f*next)-rounded(error*u),f-error),0.,1.);
        }else if abs(error)>abs(f){return start;}
        u=next;f=error;
    }
    return u;
}
@compute @workgroup_size(8,8)
fn traceHair(@builtin(global_invocation_id) pixel:vec3u){
    if any(pixel.xy>=camera.size.xy){return;}
    let u=quotient(f32(pixel.x),f32(camera.size.x));
    let v=quotient(f32(pixel.y),f32(camera.size.y));
    let a=camera.a.xyz;
    let point=round3(round3(a+round3(u*(camera.b.xyz-a)))+round3(v*(camera.c.xyz-a)));
    var o=camera.eye.xyz;
    var d=unit(point-o);
    if camera.parallel.w!=0.{o=point;d=camera.parallel.xyz;}
    let inv=vec3f(reciprocal(d.x),reciprocal(d.y),reciprocal(d.z));
    let offset=round3(o*(-inv));
    var stack:array<u32,32>;
    var sp=0u;var index=0u;var steps=0u;
    var t=1e30;var param=0.;var strand=0xffffffffu;var local=0u;
    loop{
        steps++;
        if (index&0x80000000u)!=0u{
            let first=index&0xffffffu;
            let count=(index>>24u)&127u;
            for(var j=0u;j<count;j++){
                let id=order[first+j];
                let range=ranges[id];
                for(var k=0u;k<range.y;k++){
                    let hit=segment(o,d,segments[range.x+k],t);
                    if hit.x>0.{t=hit.x;param=hit.y;strand=id;local=k;}
                }
            }
        }else{
            let n=nodes[index];
            let l=slab(n.lo0,n.hi0,inv,offset,t);
            let r=slab(n.lo1,n.hi1,inv,offset,t);
            if l>=0.&&r>=0.{
                stack[sp]=select(n.right,n.left,r<l);sp++;
                index=select(n.left,n.right,r<l);continue;
            }
            if l>=0.{index=n.left;continue;}
            if r>=0.{index=n.right;continue;}
        }
        if sp==0u{break;}
        sp--;index=stack[sp];
    }
    var normal=vec3f(0.);
    var rgb=0u;
    if t<1e30{
        let seg=segments[ranges[strand].x+local];
        let p=round3(o+round3(t*d));
        var s=param;
        if s!=0.&&s!=1.{s=tune(seg,p,s);}
        normal=unit(p-pos(seg.curve,s).xyz);
        let color=(normal+1.)*0.5;
        let channels=vec3u(min(vec3f(exactSqrt(color.x),exactSqrt(color.y),exactSqrt(color.z)),vec3f(1.))*255.);
        rgb=(channels.x<<16u)+(channels.y<<8u)+channels.z;
    }
    let id=pixel.x+pixel.y*camera.size.x;
    if captureFields{
        let at=id*12u;
        records[at]=rgb;records[at+1u]=steps;
        records[at+2u]=bitcast<u32>(t);records[at+3u]=bitcast<u32>(param);
        records[at+4u]=local;records[at+5u]=strand;
        for(var i=0u;i<3u;i++){
            records[at+6u+i]=bitcast<u32>(d[i]);
            records[at+9u+i]=bitcast<u32>(normal[i]);
        }
    }else{records[id]=rgb;}
}
