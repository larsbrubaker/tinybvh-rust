use std::process::Command;

macro_rules! cases {
    ($module:path,$float:ty,$index:ty) => {
        use $module as b;
        type Index = $index;
        fn dump<const M: usize>(
            out: &mut Vec<u8>,
            first: &[Index],
            src: &[Index],
            nodes: &[b::WideNode<M>],
        ) {
            for id in first.iter().chain(src) {
                out.extend(id.to_ne_bytes());
            }
            for x in nodes {
                for v in x.min {
                    out.extend(v.to_ne_bytes());
                }
                out.extend(x.first_tri.to_ne_bytes());
                for v in x.max {
                    out.extend(v.to_ne_bytes());
                }
                out.extend(x.tri_count.to_ne_bytes());
                for child in x.child {
                    out.extend(child.to_ne_bytes());
                }
                out.extend(x.child_count.to_ne_bytes());
            }
        }

        pub fn run<const M: usize>(input: &mut &[u8]) {
            let mesh: Vec<b::Triangle> = (0..67)
                .map(|i| {
                    let x = (i * 2) as $float;
                    let z = (i % 3) as $float / 8.;
                    [[x, 0., z], [x + 1., 0., z], [x, 1., z]]
                })
                .collect();
            let tree = b::Bvh::build_quick_with_threads(&mesh, 1);
            let source = tree.nodes();
            let mut sub_first = vec![0; source.len()];
            let mut sub_count = vec![0; source.len()];
            for (i, p) in source.iter().enumerate().rev() {
                if i == 1 {
                    continue;
                }
                if p.is_leaf() {
                    sub_first[i] = p.left_first;
                    sub_count[i] = p.tri_count;
                } else {
                    let l = p.left_first as usize;
                    sub_first[i] = sub_first[l].min(sub_first[l + 1]);
                    sub_count[i] = sub_count[l] + sub_count[l + 1];
                }
            }
            let capacity = 11 + 4 * M;
            let mut out = Vec::new();
            for mode in 0..11 {
                for merge in [false, true] {
                    out.clear();
                    let mut seed = 314159u32 + mode;
                    // Junk on leaves and one-slot entries must never be consulted.
                    let mut dist = vec![255; source.len() * M];
                    let mut flags = vec![3; source.len()];
                    for (i, p) in source.iter().enumerate() {
                        if i == 1 {
                            continue;
                        }
                        if p.is_leaf() || (merge && sub_count[i] <= 8 && i % 2 == 0) {
                            flags[i] |= 4;
                        }
                        if p.is_leaf() {
                            continue;
                        }
                        for s in 2..=M {
                            let k = match mode {
                                0 => s / 2,
                                1 => 1,
                                2 if s < M && i % 3 == 0 => 0,
                                2 => s - 1,
                                _ => {
                                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                                    if s < M && seed >> 30 == 0 {
                                        0
                                    } else {
                                        1 + (seed >> 8) as usize % (s - 1)
                                    }
                                }
                            };
                            dist[i * M + s - 1] = k as u8;
                        }
                    }
                    let decoder = b::WideDecode::<M> {
                        source,
                        dist: &dist,
                        flags: &flags,
                        sub_first: &sub_first,
                        sub_count: &sub_count,
                    };
                    for i in 0..source.len() {
                        if i == 1 {
                            continue;
                        }
                        let mut term = [7919; M];
                        let count = decoder.decode_walk(i as Index, &mut term);
                        assert!((1..=M).contains(&count));
                        assert!(term[count..].iter().all(|&id| id == 7919));
                        out.extend((count as u32).to_ne_bytes());
                        for id in term {
                            out.extend(id.to_ne_bytes());
                        }
                    }
                    let untouched = b::WideNode::<M> {
                        min: [-9.; 3],
                        max: [9.; 3],
                        first_tri: 31,
                        tri_count: 7,
                        child_count: 2,
                        reserved: [0; 3],
                        child: [99; M],
                    };
                    let mut nodes = vec![untouched; capacity];
                    let mut src = vec![401; capacity];
                    let mut first = vec![127; capacity];
                    let left = source[0].left_first as usize;
                    let l = source[left].left_first;
                    let r = source[left + 1].left_first;
                    src[1..7].copy_from_slice(&[l, Index::MAX, l + 1, r, Index::MAX, r + 1]);
                    decoder.decode_count(1..7, &src, &mut first);
                    assert_eq!([first[0], first[2], first[5], first[7]], [127, 0, 0, 127]);
                    dump(&mut out, &first, &src, &nodes);
                    let mut next = 10;
                    for count in &mut first[1..7] {
                        let n = *count;
                        *count = next;
                        next += n;
                    }
                    let mut term = [0; M];
                    let count = decoder.decode_walk(src[3], &mut term);
                    decoder.decode_emit(3, &term[..count], first[3], &mut src, &mut nodes);
                    dump(&mut out, &first, &src, &nodes);
                    for range in [4..7, 1..3] {
                        decoder.decode_write(range, &first, &mut src, &mut nodes);
                        dump(&mut out, &first, &src, &nodes);
                    }
                    for i in [0, 2, 5, 7, 8, 9, capacity - 1] {
                        assert_eq!(nodes[i], untouched);
                    }
                    let (cpp, rest) = input.split_at(out.len());
                    if let Some(i) = out.iter().zip(cpp).position(|(x, y)| x != y) {
                        panic!(
                            "{} M={M} mode={mode} merge={merge} byte={i} cpp={} rust={}",
                            stringify!($float),
                            cpp[i],
                            out[i]
                        );
                    }
                    *input = rest;
                }
            }
        }
    };
}
mod single {
    cases!(tinybvh_rust, f32, u32);
}
mod double {
    cases!(tinybvh_rust::double, f64, u64);
}

#[test]
fn public_decode_operations_preserve_scratch_ranges() {
    let exe = format!("target/decode-scratch-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/decode_scratch.cpp",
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
    let mut bytes = result.stdout.as_slice();
    single::run::<4>(&mut bytes);
    single::run::<8>(&mut bytes);
    double::run::<4>(&mut bytes);
    double::run::<8>(&mut bytes);
    assert!(bytes.is_empty());
}
