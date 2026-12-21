use std::process::Command;
macro_rules! cases {
    ($path:path,$f:ty,$i:ty,$input:ident)=>{{
        use $path as b;
        for indexed in [true,false]{
            let mesh:[b::Triangle;2]=[
                [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],
                [[2.,0.,0.],[3.,0.,0.],[2.,1.,0.]]
            ];
            let tree=if indexed{
                b::Bvh::build_indexed(mesh.as_flattened(),&[[0,1,2],[3,4,5]])
            }else{b::Bvh::build_hq(&mesh)};
            let mut w=b::VerboseBvh::from_bvh(&tree);
            let attempt=|f:&mut dyn FnMut()|std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_ok();
            let (expected,rest)=$input.split_at(2);
            assert_eq!(expected,[0,1]);
            assert_eq!(attempt(&mut || w.refit_subtree(0,false)),expected[0]!=0,"indexed={indexed}");
            assert_eq!(attempt(&mut || w.refit(&mesh)),expected[0]!=0);
            assert_eq!(w.is_over_indices(),indexed);
            assert_eq!(attempt(&mut || w.refit_subtree(0,true)),expected[1]!=0);
            $input=rest;
        }
        {
            let mesh:Vec<b::Triangle>=(0..16384).map(|i|{
                let x=(i%128) as $f;
                let y=(i/128) as $f;
                let z=(i%7) as $f;
                [[x,y,z],[x+1.,y,z],[x,y+1.,z]]
            }).collect();
            let mut tree=b::Bvh::build_quick_with_threads(&mesh,1);
            let mut serial=b::VerboseBvh::from_bvh(&tree);
            serial.optimize_with_threads(4,3,0.1,1);
            serial.sort_indices();
            let serial=serial.to_bvh();
            tree.optimize(4,3,0.1);
            assert!(tree.nodes()==serial.nodes());
            assert!(tree.primitive_indices()==serial.primitive_indices());
            let mut out=Vec::new();
            out.extend((tree.nodes().len() as $i).to_ne_bytes());
            for a in tree.nodes(){
                for x in a.min{out.extend(x.to_ne_bytes());}
                out.extend(a.left_first.to_ne_bytes());
                for x in a.max{out.extend(x.to_ne_bytes());}
                out.extend(a.tri_count.to_ne_bytes());
            }
            for x in tree.primitive_indices(){out.extend(x.to_ne_bytes());}
            let (expected,rest)=$input.split_at(out.len());
            if let Some(i)=expected.iter().zip(&out).position(|(x,y)|x!=y){
                panic!("{} parallel byte {i} cpp={} rust={}",stringify!($f),expected[i],out[i]);
            }
            $input=rest;
            let mut moved=mesh.clone();
            for (i,p) in moved.as_flattened_mut().iter_mut().enumerate(){
                p[2]=if i%3==1 {-0.0} else {0.0};
                p[0]-=(i%23) as $f/8.;
            }
            let reference=$input;
            for workers in [1,2,3,7,0]{
                $input=reference;
                let mut w=b::VerboseBvh::from_bvh(&tree);
                w.split_leaves(1);
                w.optimize_with_threads(3,2,0.1,1);
                assert!(w.nodes().iter().enumerate().skip(2).any(|(i,n)|n.parent as usize>i));
                for stage in 0..3{
                    match stage{
                        0=>w.refit_with_threads(&moved,workers),
                        1=>w.refit_subtree_with_threads(0,true,workers),
                        _=>w.refit_with_threads(&mesh,workers),
                    }
                    let mut bytes=Vec::new();
                    bytes.extend((w.nodes().len() as $i).to_ne_bytes());
                    for node in w.nodes(){
                        for x in node.min.into_iter().chain(node.max){bytes.extend(x.to_ne_bytes());}
                        for x in [node.left,node.right,node.tri_count,node.first_tri,node.parent]{bytes.extend(x.to_ne_bytes());}
                    }
                    for x in w.primitive_indices(){bytes.extend(x.to_ne_bytes());}
                    let (expected,rest)=$input.split_at(bytes.len());
                    if let Some(i)=expected.iter().zip(&bytes).position(|(x,y)|x!=y){
                        panic!("{} refit {workers} workers stage {stage} byte {i} cpp={} rust={}",stringify!($f),expected[i],bytes[i]);
                    }
                    $input=rest;
                }
            }
        }
        for n in [1,7,37,2048]{
            let mesh:Vec<b::Triangle>=(0..n).map(|i|std::array::from_fn(|k|{
                let j=if n==7{k}else{i*3+k};
                [((j*71)%199) as $f/16.,((j*67)%223) as $f/32.,((j*31)%109) as $f/8.]
            })).collect();
            let mut moved=mesh.clone();
            for p in moved.as_flattened_mut(){p[2]=p[0]-p[2];}
            let bvh=b::Bvh::build(&mesh);
            let mut w=b::VerboseBvh::from_bvh(&bvh);
            for stage in 0..10{
                let mut out=Vec::new();
                match stage{
                    1=>w.split_leaves(1),
                    2=>w.sort_indices(),
                    3=>w.merge_leaves(8),
                    4=>w.compact(),
                    5=>w.refit(&moved),
                    6=>w.optimize_with_threads(1,0,0.1,1),7=>w.optimize_with_threads(8,3,0.1,1),8=>w.sort_indices(),_=>{}
                }
                if stage<9{
                    out.extend((w.nodes().len() as $i).to_ne_bytes());
                    out.extend((w.node_count() as i32).to_ne_bytes());
                    out.extend(w.sah_cost(0).to_ne_bytes());
                    for a in w.nodes(){
                        for x in a.min{out.extend(x.to_ne_bytes());}
                        out.extend(a.left.to_ne_bytes());
                        for x in a.max{out.extend(x.to_ne_bytes());}
                        for x in [a.right,a.tri_count,a.first_tri,a.parent]{out.extend(x.to_ne_bytes());}
                    }
                    for x in w.primitive_indices(){out.extend(x.to_ne_bytes());}
                }else{
                    let copy=w.to_bvh();
                    out.extend((copy.nodes().len() as $i).to_ne_bytes());
                    for a in copy.nodes(){
                        for x in a.min{out.extend(x.to_ne_bytes());}
                        out.extend(a.left_first.to_ne_bytes());
                        for x in a.max{out.extend(x.to_ne_bytes());}
                        out.extend(a.tri_count.to_ne_bytes());
                    }
                    for x in copy.primitive_indices(){out.extend(x.to_ne_bytes());}
                }
                let (expected,rest)=$input.split_at(out.len());
                if let Some(i)=expected.iter().zip(&out).position(|(x,y)|x!=y){
                    panic!("{} n={n} stage={stage} byte {i} cpp={} rust={}",stringify!($f),expected[i],out[i]);
                }
                $input=rest;
            }
        }
    }};
}
#[test]
fn verbose_conversions_and_edits() {
    let exe = format!("target/verbose-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/verbose.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(result.status.success());
    let mut input = result.stdout.as_slice();
    cases!(tinybvh_rust, f32, u32, input);
    cases!(tinybvh_rust::double, f64, u64, input);
    assert!(input.is_empty());
}

#[test]
fn optimizer_keeps_connected_tree_and_permutation() {
    use tinybvh_rust::{Bvh, VerboseBvh};
    let mut seed = 19u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.
    };
    let mesh: Vec<_> = (0..4096)
        .map(|_| {
            let center = [sample(), sample(), sample()];
            std::array::from_fn(|_| center.map(|x| x + sample() * 0.05))
        })
        .collect();
    let original = Bvh::build_quick(&mesh);
    let mut w = VerboseBvh::from_bvh(&original);
    w.optimize(25, 8, 0.1);
    let nodes = w.nodes();
    assert_eq!(nodes[0].parent, u32::MAX);
    let mut reached = vec![false; nodes.len()];
    reached[1] = true;
    let mut stack = vec![0usize];
    let mut ids = Vec::new();
    while let Some(i) = stack.pop() {
        assert!(!std::mem::replace(&mut reached[i], true));
        let n = nodes[i];
        if n.is_leaf() {
            ids.extend_from_slice(
                &w.primitive_indices()[n.first_tri as usize..(n.first_tri + n.tri_count) as usize],
            );
        } else {
            for child in [n.left, n.right] {
                let c = nodes[child as usize];
                assert_eq!(c.parent, i as u32);
                for k in 0..3 {
                    assert!(n.min[k] <= c.min[k] && n.max[k] >= c.max[k]);
                }
                stack.push(child as usize);
            }
        }
    }
    assert!(reached.iter().all(|&x| x));
    ids.sort_unstable();
    assert!(ids.into_iter().eq(0..mesh.len() as u32));
}
