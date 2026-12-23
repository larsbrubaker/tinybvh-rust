use std::{fs, path::Path, process::Command};

macro_rules! cases {
    ($module:path,$float:ty,$index:ty) => {
        use $module as b;
        pub fn run(dir: &Path) {
            let result = Command::new(dir.join("oracle"))
                .current_dir(dir)
                .arg(size_of::<$float>().to_string())
                .output()
                .unwrap();
            assert!(result.status.success());
            let read = |name: &str| fs::read(dir.join(name)).unwrap();
            let old = read("old");
            let soup = read("soup");
            let indexed = read("indexed");
            let packed = read("packed");
            let external = read("external");
            let presplit = read("presplit");
            let tlas = read("tlas");
            let soup_bare=read("soup-bare");
            let soup_part=read("soup-part");
            let indexed_bare=read("indexed-bare");
            let indexed_part=read("indexed-part");
            let maps: Vec<_> = (0..74)
                .map(|i| if i < 37 && i % 2 == 1 { u32::MAX } else { 0 })
                .collect();
            // Swapping the last two vertices changes barycentrics while
            // preserving every bound. File geometry keeps the original order.
            let mut mesh: Vec<b::Triangle> = (0..37)
                .map(|i| {
                    let x = (2 * i) as $float;
                    [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
                })
                .collect();
            let mut wider = mesh.clone();
            for triangle in &mut wider {
                triangle[1][0] += 0.5;
            }
            let mut padded=wider.clone();
            padded.resize(74,[[0.;3];3]);
            let saved_padded=read("padded");
            let vertices = mesh.as_flattened().to_vec();
            let faces: Vec<[$index; 3]> = (0..37).map(|i| [3 * i, 3 * i + 2, 3 * i + 1]).collect();
            let stride = if size_of::<$float>() == 4 { 32 } else { 48 };
            let mut bytes = Vec::new();
            for p in vertices.iter().chain([&[99., 98., 97.]]) {
                for v in p {
                    bytes.extend(v.to_ne_bytes());
                }
                bytes.resize(bytes.len() + stride / 2 - size_of::<b::Vec3>(), 0);
                bytes.resize(bytes.len() + stride / 2, 0x5a);
            }

            let extra = b::VertexSlice::new(&bytes, vertices.len() + 1, stride).unwrap();
            let strided = b::VertexSlice::new(&bytes, vertices.len(), stride).unwrap();
            for triangle in &mut mesh {
                triangle.swap(1, 2);
            }

            let mut original = b::Bvh::load(&old).unwrap();
            original.set_opacity_micro_maps(&maps, 4);
            let mut dst = b::BvhSlot::from(original);
            let mut expected = result.stdout.as_slice();
            let mut held = b::BvhSlot::default();
            let empty = b::BvhSlot::default();
            for stage in 0..44 {
                let ok = match stage {
                    0 => dst.reload_with_mesh(&soup, &mesh[..36]),
                    1 => dst.reload_indexed(&indexed, &vertices, &faces[..36]),
                    2 => dst.reload(&packed),
                    3 => dst.reload_indexed(&soup, &vertices, &faces),
                    4 => dst.reload(&soup),
                    5 => dst.reload_with_mesh(&soup, &mesh),
                    6 => dst.reload(&external),
                    7 => dst.reload_with_mesh(&external, &mesh),
                    8 => dst.reload_with_mesh(&indexed, &mesh),
                    9 => dst.reload(&indexed),
                    10 => dst.reload_indexed(&indexed, &vertices, &faces),
                    11 => dst.reload_strided(&soup, strided, None),
                    12 => dst.reload_strided(&indexed, strided, Some(&faces)),
                    13 => dst.reload_with_mesh(&presplit, &wider),
                    14 => dst.reload(&presplit),
                    15 => dst.reload_with_mesh(&tlas, &mesh[..2]),
                    16 => dst.reload(&soup),
                    17 => dst.reload_with_mesh(&presplit,&padded),
                    18 => dst.reload(&saved_padded),
                    19 | 26 | 31 | 43 => dst.reload_strided(&soup, extra, None),
                    20 => dst.reload(&indexed),
                    21..=23 | 27 | 28 | 30 => Ok(()),
                    24 => {
                        let tree = dst.tree().unwrap();
                        let nodes = tree.nodes().as_ptr();
                        let indices = tree.primitive_indices().as_ptr();
                        let moved = dst.release_ownership().unwrap();
                        assert_eq!(nodes, moved.nodes().as_ptr());
                        assert_eq!(indices, moved.primitive_indices().as_ptr());
                        held = moved.into();
                        Ok(())
                    }
                    25 => {
                        assert!(dst.release_ownership().is_none());
                        Ok(())
                    }
                    29 => {
                        dst = held.release_ownership().unwrap().into();
                        Ok(())
                    }
                    32 => dst.reload_with_mesh(&soup_bare,&mesh),
                    33 => dst.reload_indexed(&indexed_bare,&vertices,&faces[..36]),
                    34 => dst.reload_with_mesh(&indexed_bare,&mesh),
                    35 => dst.reload_indexed(&indexed_bare,&vertices,&faces),
                    36 => dst.reload(&soup_bare),
                    37 => dst.reload_with_mesh(&soup_part,&mesh),
                    38 => dst.reload_strided(&indexed_part,strided,Some(&faces)),
                    39 => dst.reload_strided(&soup_part,strided,None),
                    40 => dst.reload_owned(&indexed_bare),
                    41 => dst.reload_indexed(&indexed_part,&vertices,&faces),
                    42 => dst.reload_indexed(&soup_part,&vertices,&faces),
                    _ => unreachable!(),
                }
                .is_ok();
                assert_eq!(
                    ok,
                    matches!(stage, 4 | 5 | 7 | 9..=12 | 14 | 16..=32 | 35 | 37..=39 | 41 | 43),
                    "stage {stage}"
                );
                // A scoped borrow is the non-owning alias. Dropping it leaves
                // the owner untouched and the detached receiver at defaults.
                let dst = match stage {
                    22 => &empty,
                    28 | 29 => &held,
                    _ => &dst,
                };
                assert_eq!(
                    dst.tree().is_none(),
                    matches!(stage, 3 | 6 | 8 | 15 | 22 | 24 | 25 | 29 | 34 | 36 | 40 | 42),
                    "stage {stage}"
                );
                assert_eq!(dst.has_opacity_micro_maps(),stage != 22);
                let mut row = vec![ok as u8, dst.has_opacity_micro_maps() as u8];
                row.extend(
                    [
                        dst.is_refittable(),
                        dst.is_rebuildable(),
                        dst.may_have_holes(),
                        dst.has_ordered_nodes(),
                        dst.is_over_aabbs(),
                        dst.is_over_indices(),
                    ]
                    .map(u8::from),
                );
                row.extend(dst.costs().traversal.to_ne_bytes());
                row.extend(dst.costs().intersection.to_ne_bytes());
                if let Some(tree) = dst.tree() {
                    row.extend((tree.nodes().len() as $index).to_ne_bytes());
                    row.extend((tree.primitive_indices().len() as $index).to_ne_bytes());
                    for (i, node) in tree.nodes().iter().enumerate() {
                        if i == 1 {
                            continue;
                        }
                        for v in node.min.into_iter().chain(node.max) {
                            row.extend(v.to_ne_bytes());
                        }
                        row.extend(node.left_first.to_ne_bytes());
                        row.extend(node.tri_count.to_ne_bytes());
                    }
                    for id in tree.primitive_indices() {
                        row.extend(id.to_ne_bytes());
                    }
                    for i in 0..38 {
                        let mut ray =
                            b::Ray::new([(2 * i) as $float + 0.125, 0.25, 3.], [0., 0., -1.], 7.);
                        row.push(tree.is_occluded(&ray) as u8);
                        row.extend(tree.intersect(&mut ray).to_ne_bytes());
                        if i == 1 && !matches!(stage,14|17|18) {
                            let u = if matches!(stage, 5 | 7 | 10 | 12 | 13 | 32 | 33 | 35 | 37 | 38 | 41) {
                                0.25
                            } else {
                                0.125
                            };
                            assert_eq!(ray.hit.u, u, "stage {stage} geometry");
                        }
                        for v in [ray.hit.t, ray.hit.u, ray.hit.v] {
                            row.extend(v.to_ne_bytes());
                        }
                        row.extend(ray.hit.prim.to_ne_bytes());
                        row.extend(ray.hit.inst.to_ne_bytes());
                    }
                } else {
                    row.extend([0; 2 * size_of::<$index>()]);
                }
                let (cpp, rest) = expected.split_at(row.len());
                if let Some(i) = row.iter().zip(cpp).position(|(r, c)| r != c) {
                    panic!(
                        "{} stage {stage} byte {i} cpp={} rust={}",
                        stringify!($float),
                        cpp[i],
                        row[i]
                    );
                }
                expected = rest;
            }
            assert!(expected.is_empty());
            // An external load still needs all node and ID bytes. An
            // embedded load additionally needs all declared geometry.
            for (bare,full,has_faces) in [(&soup_bare,&soup,false),(&indexed_bare,&indexed,true)] {
                assert_eq!(bare,&full[..bare.len()]);
                for end in bare.len()..full.len() {
                    let src=&full[..end];
                    assert!(b::Bvh::load(src).is_err());
                    let tree=if has_faces {
                        b::Bvh::load_indexed(src,&vertices,&faces)
                    } else {
                        b::Bvh::load_with_mesh(src,&mesh)
                    }.unwrap_or_else(|e|panic!("external load at {end}: {e}"));
                    let mut ray=b::Ray::new([2.125,0.25,3.],[0.,0.,-1.],7.);
                    tree.intersect(&mut ray);
                    assert_eq!((ray.hit.prim,ray.hit.u),(1,0.25));
                }
            }
            assert!(b::Bvh::load_strided(&indexed_part,strided,Some(&faces)).is_ok());
            assert!(b::Bvh::load_strided(&soup_part,strided,None).is_ok());
            assert!(b::Bvh::load_with_mesh(&soup_bare[..soup_bare.len()-1],&mesh).is_err());
            assert!(b::Bvh::load_indexed(&indexed_bare[..indexed_bare.len()-1],&vertices,&faces).is_err());
            // Only the unused suffix is padding. Dropping an interior ID
            // or referencing an ID outside the geometry is still invalid.
            let padded_tree=b::Bvh::load(&saved_padded).unwrap();
            let width=size_of::<$index>();
            let object=if width==4 {400} else {464};
            let offset=4+width+object+padded_tree.nodes().len()*8*width;
            for replacement in [0 as $index,74] {
                let mut bad=saved_padded.clone();
                for (i,&id) in padded_tree.primitive_indices().iter().enumerate() {
                    if id==1 {
                        let start=offset+i*width;
                        bad[start..start+width].copy_from_slice(&replacement.to_ne_bytes());
                    }
                }
                assert!(b::Bvh::load(&bad).is_err());
            }
            // Save all 112 vertices including the incomplete final triangle.
            // Compare the vertex/index counts and all serialized vertex bytes.
            let cpp = read("trailing");
            let mut rust = Vec::new();
            dst.tree().unwrap().save(&mut rust, true).unwrap();
            let start = cpp.len() - 8 - (vertices.len() + 1) * (stride / 2);
            assert_eq!(&cpp[start..start + 4], &112u32.to_ne_bytes());
            assert_eq!(&rust[start..], &cpp[start..]);
            for source in [&rust, &cpp] {
                let mut saved = Vec::new();
                let tree = b::Bvh::load(source).unwrap();
                tree.save(&mut saved, true).unwrap();
                assert_eq!(&saved[start..], &cpp[start..]);
            }
        }
    };
}
mod single {
    use super::*;
    cases!(tinybvh_rust, f32, u32);
}
mod double {
    use super::*;
    cases!(tinybvh_rust::double, f64, u64);
}
#[test]
fn binary_reload_failure_phases_and_geometry_precedence() {
    let dir = std::env::current_dir()
        .unwrap()
        .join(format!("target/binary-reload-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/binary_reload.cpp",
                "-o"
            ])
            .arg(dir.join("oracle"))
            .status()
            .unwrap()
            .success()
    );
    single::run(&dir);
    double::run(&dir);
    fs::remove_dir_all(dir).unwrap();
}
