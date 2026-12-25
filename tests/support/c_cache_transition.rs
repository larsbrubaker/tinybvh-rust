mod packed_payload;
use super::{
    cache_alloc::{status, Pool},
    info, oracle, settings, take,
};
use std::{fs, sync::Arc};
use tinybvh_rust::{c_api::*, BvhContext, CpuKernel};

const LAYOUTS: [Layout; 11] = [
    Layout::Double,
    Layout::Cpu4Double,
    Layout::Bvh,
    Layout::Gpu,
    Layout::Cpu4,
    Layout::Cpu8,
    Layout::Gpu4,
    Layout::Cw,
    Layout::Amd4,
    Layout::Amd8,
    Layout::Dobb,
];

#[path = "c_dobb_alloc.rs"]
mod dobb_alloc;

macro_rules! handle_checks {
    ($name:ident, $handle:ident, $geometry:ident, $view:ident, $float:ty, $index:ty, $stride:expr, $state:ident, $($extra:ident),*) => {
        fn $state(input: &mut &[u8], h: &$handle<'_>, pool: &Pool, label: &str) {
            info(input, h.info().unwrap());
            settings::snapshot(input, h.get_settings().unwrap());
            for which in [Buffer::Nodes, Buffer::Triangles, Buffer::PrimIndices] {
                let b = h.buffer(which);
                status(input, b.map(|_| ()));
                let Ok(view) = b else { continue };
                let size = u32::from_ne_bytes(take(input)) as usize;
                let mut out = Vec::with_capacity(size);
                match view {
                    $view::Packed(v) => {
                        pool.owns(v);
                        for line in v {
                            out.extend(line.0);
                        }
                    }
                    $view::Nodes(v) => {
                        pool.owns(v);
                        for (i, n) in v.iter().enumerate() {
                            if i == 1 {
                                out.resize(out.len() + size_of_val(n), 0);
                                continue;
                            }
                            for x in n.min {
                                out.extend(x.to_ne_bytes());
                            }
                            out.extend(n.left_first.to_ne_bytes());
                            for x in n.max {
                                out.extend(x.to_ne_bytes());
                            }
                            out.extend(n.tri_count.to_ne_bytes());
                        }
                    }
                    $view::PrimIndices(v) => {
                        pool.owns(v);
                        for x in v {
                            out.extend(x.to_ne_bytes());
                        }
                    } $($view::$extra(v) => {
                        pool.owns(v);
                        payload!($extra, v, out);
                    })*
                }
                packed_payload::compare_payload(
                    h.layout() as i32,
                    &input[..size],
                    &out,
                    &format!("{label} {which:?}"),
                );
                *input = &input[size..];
            }
        }

        fn $name(input: &mut &[u8], attempt: &Attempt<'_>) {
            let Attempt {
                source,
                dest,
                indexed,
                mode,
                disk,
                path,
                image,
                label,
            } = *attempt;
            #[repr(align(16))]
            struct Aligned([u8; 93 * $stride]);
            let mut vertices = Aligned([0; 93 * $stride]);
            for (i, v) in vertices.0.chunks_exact_mut($stride).enumerate() {
                let w = size_of::<$float>();
                let x = (2 * (i / 3) + usize::from(i % 3 == 1)) as $float;
                let y = usize::from(i % 3 == 2) as $float;
                v[..w].copy_from_slice(&x.to_ne_bytes());
                v[w..2 * w].copy_from_slice(&y.to_ne_bytes());
            }
            let faces: Vec<[$index; 3]> = (0..31)
                .rev()
                .map(|j| [3 * j, 3 * j + 1, 3 * j + 2])
                .collect();
            let old = $geometry {
                vertices: Some(&vertices.0),
                vertex_count: 21,
                prim_count: 7,
                ..Default::default()
            };
            let supplied = match mode {
                0 => None,
                1 => Some(old),
                _ => Some($geometry {
                    vertex_count: 93,
                    prim_count: 31,
                    indices: (indexed ^ (mode == 3)).then_some(&faces),
                    ..old
                }),
            };
            let pool = Arc::new(Pool::new(0));
            let mut h =
                $handle::new_with_allocator(dest as i32, &BvhContext::serial(), pool.clone()).unwrap();
            h.set_settings(Settings {
                flags: BUILD_BINNED,
                c_int: 4.5,
                c_trav: 1.25,
                ..Default::default()
            })
            .unwrap();
            h.build_strided(old, Quality::Default).unwrap();
            pool.trace(input);
            let result = if disk {
                h.load(path, supplied)
            } else {
                h.load_bytes(path.to_str().unwrap(), image, supplied)
            };
            pool.trace(input);
            status(input, result);
            let expected = remaining_count(source, dest, mode);
            assert_eq!(result.is_ok(), expected == 31, "{label}");
            assert_eq!(h.info().unwrap().prim_count, expected, "{label}");
            $state(input, &h, &pool, label);
            let result = h.build_strided(old, Quality::Default);
            pool.trace(input);
            status(input, result);
            $state(input, &h, &pool, label);
            drop(h);
            pool.trace(input);
            pool.check();
        }
    };
}

macro_rules! payload {
    (Blocks,$v:ident,$out:ident) => {
        for x in $v.as_flattened() {
            $out.extend(x.to_ne_bytes());
        }
    };
    (Vertices,$v:ident,$out:ident) => {
        for x in $v.as_flattened() {
            $out.extend(x.to_ne_bytes());
        }
    };
    ($kind:ident,$v:ident,$out:ident) => {
        for x in $v {
            $out.extend(x.to_ne_bytes());
        }
    };
}

// Start with seven triangles. A same-width binary cache can initialize
// every loadable layout. A packed file can replace only its own layout.
// Binary receivers release the old buffers before checking index kind.
fn remaining_count(source: Layout, dest: Layout, mode: u8) -> u64 {
    let binary = matches!(source, Layout::Bvh | Layout::Double);
    let double = |l| matches!(l, Layout::Double | Layout::Cpu4Double);
    if dest == Layout::Dobb
        || double(source) != double(dest)
        || (!binary && source != dest)
        || mode == 1
    {
        7
    } else if binary && source == dest && mode == 3 {
        0
    } else {
        31
    }
}

struct Attempt<'a> {
    source: Layout,
    dest: Layout,
    indexed: bool,
    mode: u8,
    disk: bool,
    path: &'a std::path::Path,
    image: &'a [u8],
    label: &'a str,
}

handle_checks!(
    double,
    DoubleHandle,
    DoubleGeometry,
    DoubleBuffer,
    f64,
    u64,
    24,
    double_state,
);
handle_checks!(
    single,
    SingleHandle,
    SingleGeometry,
    SingleBuffer,
    f32,
    u32,
    16,
    state,
    Blocks,
    Vertices,
    GpuNodes,
    DobbNodes
);

#[test]
fn replace_live_handles() {
    let dir = std::env::temp_dir().join(format!("layout-replacement-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let reference = oracle(CpuKernel::native(), &dir, dir.to_str().unwrap(), true);
    let mut records = reference.as_slice();
    for indexed in [false, true] {
        for source in LAYOUTS {
            if matches!(source, Layout::Gpu | Layout::Dobb) {
                continue;
            }
            let path = dir.join(format!("{}-{}", source as i32, u8::from(indexed)));
            let image = fs::read(&path).unwrap();
            for dest in LAYOUTS {
                for mode in 0..4 {
                    let mut next = records;
                    for disk in [false, true] {
                        let mut input = records;
                        let label = format!(
                            "{source:?} to {dest:?} indexed {indexed} mode {mode} disk {disk}"
                        );
                        let attempt = Attempt {
                            source,
                            dest,
                            indexed,
                            mode,
                            disk,
                            path: &path,
                            image: &image,
                            label: &label,
                        };
                        if matches!(dest, Layout::Double | Layout::Cpu4Double) {
                            double(&mut input, &attempt);
                        } else {
                            single(&mut input, &attempt);
                        }
                        if disk {
                            assert_eq!(next.len(), input.len());
                        }
                        next = input;
                    }
                    records = next;
                }
            }
        }
    }
    dobb_alloc::compare(&mut records);
    assert!(records.is_empty());
    fs::remove_dir_all(dir).unwrap();
}
