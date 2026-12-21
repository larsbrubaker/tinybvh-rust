@group(0) @binding(14) var<storage,read> mathTable:array<u32>;
override intervalShift:u32=14u;
fn timesFraction(a:i32,t:i32)->i32{
    // Split before multiplying to keep both products within 32 bits.
    return (a>>intervalShift)*t+(((a&((1i<<intervalShift)-1))*t)>>intervalShift);
}
fn interpolateTable(base:u32,corrections:u32,key:u32)->i32{
    let t=i32(key&((1u<<intervalShift)-1u));
    let start=base+(key>>intervalShift)*8u;
    let q=i32(mathTable[start+3u])+timesFraction(i32(mathTable[start+4u]),t);
    let r=i32(mathTable[start+2u])+timesFraction(q,t);
    let y=i32(mathTable[start+1u])+timesFraction(r,t);
    var result=i32(mathTable[start])+(y>>16u);
    let frac=y&65535;
    if min(frac,65535-frac)<i32(mathTable[start+7u]){
        var lo=mathTable[start+5u];
        var hi=mathTable[start+6u];
        while lo<hi{
            let mid=(lo+hi)>>1u;
            let word=mathTable[corrections+(mid>>1u)];
            let term=(word>>((mid&1u)*16u))&65535u;
            let index=i32(term>>1u);
            if index<t{lo=mid+1u;}
            else if index>t{hi=mid;}
            else{result+=select(-1,1,(term&1u)!=0u);break;}
        }
    }
    return result;
}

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
