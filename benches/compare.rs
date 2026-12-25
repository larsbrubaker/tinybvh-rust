//! cargo bench --bench compare. Set NATIVE_CPP=1 to select the upstream
//! optimized builder. Both modes require matching hit fields and costs.
use std::{
    io::Write,
    process::{Command, Stdio},
    time::Instant,
};
fn median<const N: usize>(mut samples: Vec<[f64; N]>) -> [f64; N] {
    assert_eq!(samples.len(), 6);
    samples.remove(0);
    std::array::from_fn(|i| {
        samples.sort_by(|a, b| a[i].total_cmp(&b[i]));
        samples[2][i]
    })
}
fn cpp<const N: usize>(
    input: &[u8],
    width: usize,
    threads: usize,
    native: bool,
) -> ([f64; N], Vec<u8>) {
    let mut child = Command::new("target/bench-cpp")
        .arg(width.to_string())
        .arg(threads.to_string())
        .arg(if native { "1" } else { "0" })
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    let out = child.wait_with_output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{log}");
    let times = log
        .lines()
        .filter_map(|l| l.strip_prefix("TIMING "))
        .map(|line| {
            let mut vals = line.split_whitespace();
            std::array::from_fn(|_| vals.next().unwrap().parse().unwrap())
        })
        .collect();
    (median(times), out.stdout)
}
use tinybvh_rust::SimdBuilder;

macro_rules! bench {
    ($float:ty,$module:ident,$threads:expr,$native:expr,$raw:expr,$layouts:tt)=>{{
        use $module::{Bvh,Ray,Triangle,FAR};
        type F=$float;
        let mut lo=[FAR;3];let mut hi=[-FAR;3];
        let triangles:Vec<Triangle>=$raw[4..].as_chunks::<48>().0.iter().map(|record|{
            std::array::from_fn(|v|std::array::from_fn(|k|{
                let i=v*16+k*4;
                let x=f32::from_le_bytes(record[i..i+4].try_into().unwrap()) as F;
                lo[k]=lo[k].min(x);hi[k]=hi[k].max(x);x
            }))
        }).collect();
        const SIDE:usize=256;
        let rays:Vec<_>=(0..SIDE*SIDE).map(|i|{
            let x=lo[0]+(hi[0]-lo[0])*((i%SIDE) as F+0.5)/SIDE as F;
            let y=lo[1]+(hi[1]-lo[1])*((i/SIDE) as F+0.5)/SIDE as F;
            Ray::new([x,y,hi[2]+(hi[2]-lo[2])*0.5],[0.,0.,-1.],FAR)
        }).collect();
        let mut input=Vec::new();
        input.extend((triangles.len() as u32).to_ne_bytes());
        input.extend((rays.len() as u32).to_ne_bytes());
        for x in triangles.iter().flatten().flatten(){input.extend(x.to_ne_bytes());}
        for r in &rays{for x in r.origin.into_iter().chain(r.direction){input.extend(x.to_ne_bytes());}}
        let width=size_of::<F>();
        if std::env::var_os("PACKED").is_some(){
            let (baseline,expected)=cpp::<{3*$layouts+8}>(&input,width,$threads,$native);
            let mut times=Vec::new();
            let mut bytes=Vec::new();
            let mut maintenance=Vec::new();
            // The same 8x8 maps and final edge word as reference.cpp.
            let maps:Vec<u32>=(0..2*triangles.len()+1)
                .map(|j|0x5a3c9741^(j as u32).wrapping_mul(0x9e3779b9)).collect();
            let mut moved=triangles.clone();
            for v in moved.iter_mut().flatten(){v[2]+=0.25;}
            for rep in 0..6 {
                let mut row=[0.;3*$layouts+8];
                macro_rules! queries {
                    ($tree:expr,$offset:expr)=>{{
                        let tree=$tree;
                        let mut out=rays.clone();
                        let start=Instant::now();
                        let costs=tree.intersect_batch(&mut out,$threads);
                        row[$offset+1]=start.elapsed().as_secs_f64()*1000.;
                        let start=Instant::now();
                        let shadow=tree.occluded_batch(&rays,$threads);
                        row[$offset+2]=start.elapsed().as_secs_f64()*1000.;
                        if rep==5 {for (i,r) in out.iter().enumerate(){
                            for x in [r.hit.t,r.hit.u,r.hit.v]{bytes.extend(x.to_ne_bytes())}
                            bytes.extend(r.hit.prim.to_ne_bytes());bytes.push(shadow[i] as u8);
                            bytes.extend(costs[i].to_ne_bytes());
                        }}
                    }}
                }
                macro_rules! cpu {
                    ($lanes:literal,$offset:literal)=>{{
                        let cfg=tinybvh_rust::BuildSettings{threads:$threads,simd:None,..Default::default()};
                        let start=Instant::now();
                        let mut tree=$module::DynamicCpuBvh::<$lanes>::build(&triangles,cfg);
                        row[$offset]=start.elapsed().as_secs_f64()*1000.;
                        if $native { tree.set_kernel(tinybvh_rust::CpuKernel::native()); }
                        queries!(tree.packed(),$offset);
                        tree.set_opacity_micro_maps(&maps,8);
                        queries!(tree.packed(),$offset+2);
                        tree.set_opacity_micro_maps(&[],0);
                        for step in 0..2 {
                            let start=Instant::now();
                            if step==0 {tree.refit(&moved)} else {tree.optimize(4,8)}
                            row[$offset+5+step]=start.elapsed().as_secs_f64()*1000.;
                            if rep==5 {
                                maintenance.extend(tree.packed().sah_cost().to_ne_bytes());
                                maintenance.extend((tree.packed().lines().len() as u32).to_ne_bytes());
                            }
                        }
                    }}
                }
                cpu!(4,0);
                cpu!(8,7);
                #[allow(unused_macros)]
                macro_rules! profile {
                    ($builder:expr,$offset:literal)=>{{
                        let start=Instant::now();
                        let owner=$builder;
                        row[$offset]=start.elapsed().as_secs_f64()*1000.;
                        queries!(&owner,$offset);
                    }}
                }
                macro_rules! oriented {
                    (single)=>{profile!(single::DobbBvh::build(&triangles,$threads),14)};
                    (double)=>{};
                }
                oriented!($module);
                macro_rules! bonsai_hq {
                    (4)=>{{
                        let mut options=single::SimdBuildOptions::new(SimdBuilder::native().unwrap());
                        options.threads=$threads;
                        options.spatial_splits=true;
                        profile!(Bvh::build_simd(&triangles, options),17);
                    }};
                    (3)=>{};
                    (2)=>{};
                }
                bonsai_hq!($layouts);
                times.push(row);
            }
            let (expected,stats)=expected.split_at(bytes.len());
            assert_eq!(stats,maintenance,"refit and optimization SAH and block counts");
            let result=median(times);
            let ratio:[f64;3*$layouts+8]=std::array::from_fn(|i|result[i]/baseline[i]);
            let stride=4*width+5;
            let mut diffs=[[0usize;3];$layouts+2];
            for (i,(a,b)) in bytes.chunks(stride).zip(expected.chunks(stride)).enumerate(){
                let d=&mut diffs[i/rays.len()];
                d[0]+=usize::from(a[..4*width]!=b[..4*width]);
                d[1]+=usize::from(a[4*width]!=b[4*width]);
                d[2]+=usize::from(a[stride-4..]!=b[stride-4..]);
            }
            println!("{} {:2} workers | C++ {:6.2?} Rust {:6.2?} ratio {:4.2?} | differences {diffs:?}",stringify!($float),$threads,baseline,result,ratio);
            assert_eq!(diffs,[[0;3];$layouts+2]);
        }else{
        let (baseline,expected)=cpp::<17>(&input,width,$threads,$native);
        let mut times=Vec::new();
        let mut bytes=Vec::new();
        for rep in 0..6{
            let start=Instant::now();
            let mut tree=Bvh::build_configured(&triangles,tinybvh_rust::BuildSettings {
                threads:$threads,
                simd: if $native { SimdBuilder::native() } else { None },
                ..Default::default()
            });
            let build=start.elapsed();
            let mut out=rays.clone();
            let start=Instant::now();
            let costs=tree.intersect_batch(&mut out,$threads);
            let hit=start.elapsed();
            let start=Instant::now();
            let shadow=tree.occluded_batch(&rays,$threads);
            let any=start.elapsed();
            // C++ ConvertFrom compacts unordered input in the first timer.
            // Both widths then share the same ordered tree and permutation.
            let options=$module::WideOptions { threads:$threads, ..Default::default() };
            let start=Instant::now();
            let wide4=$module::MbvhSlot::<4>::convert_from(&mut tree,options);
            let four=start.elapsed();
            let ordered=wide4.binary().unwrap();
            let start=Instant::now();
            let wide8=$module::MbvhSlot::<8>::from_bvh(ordered,options);
            let eight=start.elapsed();
            std::hint::black_box((&wide4,&wide8));
            let mut quick=Bvh::build_quick_with_threads(&triangles,1);
            let start=Instant::now();
            quick.optimize_with_threads(4,8,0.1,$threads);
            let optimize=start.elapsed();
            let start=Instant::now();
            let spatial=Bvh::build_hq_with_threads(&triangles,$threads,false);
            let hq=start.elapsed();
            let mut animated=Bvh::build_quick_with_threads(&triangles,1);
            let mut verbose=$module::VerboseBvh::from_bvh(&animated);
            let mut animated4=$module::Mbvh::<4>::with_threads(&animated,0,1);
            let mut animated8=$module::Mbvh::<8>::with_threads(&animated,0,1);
            let mut moved=triangles.clone();
            for v in moved.iter_mut().flatten(){v[2]+=0.25;}
            let start=Instant::now();
            animated.refit_with_threads(&moved,$threads);
            let refit=start.elapsed();
            let start=Instant::now();
            verbose.refit_with_threads(&moved,$threads);
            let verbose_refit=start.elapsed();
            let start=Instant::now();
            animated4.refit_with_threads(&animated,$threads);
            let refit4=start.elapsed();
            let start=Instant::now();
            animated8.refit_with_threads(&animated,$threads);
            let refit8=start.elapsed();
            let mut fitted=Bvh::build_quick_with_threads(&triangles,1);
            let start=Instant::now();
            fitted.fit_leaves_with_threads(4,$threads);
            let fit=start.elapsed();
            let start=Instant::now();
            fitted.compact_with_threads($threads);
            let compact=start.elapsed();
            let start=Instant::now();
            let mut sweep=Bvh::build_configured(&triangles,tinybvh_rust::BuildSettings{
                threads:$threads,simd:None,use_full_sweep:true,..Default::default()
            });
            let sweep_time=start.elapsed();
            let start=Instant::now();
            let hp=Bvh::build_configured(&triangles,tinybvh_rust::BuildSettings{
                threads:$threads,simd:None,use_hploc:true,..Default::default()
            });
            let hp_time=start.elapsed();
            let start=Instant::now();
            let mut presplit=Bvh::build_configured(&triangles,tinybvh_rust::BuildSettings{
                threads:$threads,simd:None,presplit_factor:Some(0.3),presplit_post_pass:true,..Default::default()
            });
            let presplit_time=start.elapsed();
            let start=Instant::now();
            let mut binned=Bvh::build_configured(&triangles,tinybvh_rust::BuildSettings{
                threads:$threads,simd:if $native {SimdBuilder::native()}else{None},binned_bvh:true,..Default::default()
            });
            let binned_time=start.elapsed();
            // Match the reference's serial compaction outside the timer.
            if rep==5{sweep.compact_with_threads(1);presplit.compact_with_threads(1);binned.compact_with_threads(1);}
            times.push([build,hit,any,four,eight,optimize,hq,refit,fit,compact,verbose_refit,refit4,refit8,sweep_time,hp_time,presplit_time,binned_time].map(|d|d.as_secs_f64()*1000.));
            if rep==5{for (i,r) in out.iter().enumerate(){
                for x in [r.hit.t,r.hit.u,r.hit.v]{bytes.extend(x.to_ne_bytes())}
                bytes.extend(r.hit.prim.to_ne_bytes());bytes.push(shadow[i] as u8);
                bytes.extend(costs[i].to_ne_bytes());
            }
            for tree in [&quick,&spatial,&animated,&fitted,&sweep,&hp,&presplit,&binned] {
            for (i,n) in tree.nodes().iter().enumerate(){
                if i==1{continue;}
                for v in n.min {bytes.extend(v.to_ne_bytes());}
                bytes.extend(n.left_first.to_ne_bytes());
                for v in n.max {bytes.extend(v.to_ne_bytes());}
                bytes.extend(n.tri_count.to_ne_bytes());
            }
            for id in tree.primitive_indices(){bytes.extend(id.to_ne_bytes());}
            }
            for (i,n) in verbose.nodes().iter().enumerate(){
                if i==1{continue;}
                for v in n.min.into_iter().chain(n.max){bytes.extend(v.to_ne_bytes());}
            }
            fn record_wide<const M: usize>(bytes: &mut Vec<u8>, wide: &$module::Mbvh<M>) {
                bytes.extend((wide.nodes().len() as u64).to_ne_bytes());
                for n in wide.nodes(){
                    for v in n.min.into_iter().chain(n.max){bytes.extend(v.to_ne_bytes());}
                    bytes.extend(n.tri_count.to_ne_bytes());
                    if n.is_leaf(){bytes.extend(n.first_tri.to_ne_bytes());}
                    bytes.extend(n.child_count.to_ne_bytes());
                    for id in &n.child[..n.child_count as usize]{bytes.extend(id.to_ne_bytes());}
                }
            }
            record_wide(&mut bytes,&animated4);
            record_wide(&mut bytes,&animated8);
            record_wide(&mut bytes,wide4.wide().unwrap());
            record_wide(&mut bytes,wide8.wide().unwrap());
            bytes.extend((ordered.primitive_indices().len() as u64).to_ne_bytes());
            for id in ordered.primitive_indices(){bytes.extend(id.to_ne_bytes());}
            }
        }
        let result=median(times);
        let stride=4*width+5;
        assert_eq!(bytes.len(),expected.len());
        let (actual_tree,expected_tree)=(&bytes[rays.len()*stride..],&expected[rays.len()*stride..]);
        if let Some(i)=actual_tree.iter().zip(expected_tree).position(|(a,b)|a!=b){panic!("binary, verbose or wide tree differs at byte {i} (Rust {}, C++ {})",actual_tree[i],expected_tree[i]);}
        let differences=bytes.chunks(stride).zip(expected.chunks(stride)).take(rays.len()).filter(|(x,y)|x[..stride-4]!=y[..stride-4]).count();
        let ratio:[f64;17]=std::array::from_fn(|i|result[i]/baseline[i]);
        println!("{} {:2} workers | C++ {:6.2?} Rust {:6.2?} ratio {:4.2?} | {differences} hit differences",stringify!($float),$threads,baseline,result,ratio);
        assert!(bytes==expected,"reference outputs or costs differ");
        }
    }}
}
fn main() {
    let packed = std::env::var_os("PACKED").is_some();
    let native = std::env::var_os("NATIVE_CPP").is_some();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(packed.then_some("-DPACKED"))
            .args((packed && !native).then_some("-DTINYBVH_NO_SIMD"))
            .args([
                "-std=c++17",
                "-O3",
                "-march=native",
                "-ffp-contract=off",
                "-Icpp-reference",
                "benches/reference.cpp",
                "-pthread",
                "-o",
                "target/bench-cpp"
            ])
            .status()
            .unwrap()
            .success()
    );

    let count = std::thread::available_parallelism().map_or(1, usize::from);
    let raw = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    if packed {
        println!("Bunny, 65536 rays, native C++ kernels={native}. Median ms [build, closest, occlusion, mapped closest, mapped occlusion, refit, optimize] for CPU4 and CPU8, then [build, closest, occlusion] for f32 DOBB and native f32 Bonsai HQ. Differences [hit, occlusion, cost].");
    } else {
        println!("Bunny, 65536 rays, native C++ builder={native}. Median ms [build, closest, occlusion, MBVH4, MBVH8, optimize, HQ, refit, fit leaves, compact, verbose refit, MBVH4 refit, MBVH8 refit, full sweep, H-PLOC, presplit binned, binned] after warmup.");
    }
    use tinybvh_rust::{self as single, double};
    for n in [1, count] {
        if packed && native && SimdBuilder::native().is_some() {
            bench!(f32, single, n, native, raw, 4);
        } else {
            bench!(f32, single, n, native, raw, 3);
        }
        bench!(f64, double, n, native, raw, 2);
        if count == 1 {
            break;
        }
    }
}
