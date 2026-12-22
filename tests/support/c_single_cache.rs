use super::{
    cache_fields,
    cache_protocol::{file, status},
    read, settings,
    single_build::inspect,
    single_maintenance, CpuKernel,
};
use std::path::Path;
use tinybvh_rust::c_api::*;
use tinybvh_rust::Ray;

const FILES: [&str; 3] = [
    "single-protocol.bvh",
    "single-protocol.cpu4",
    "single-protocol.cpu8",
];
const LAYOUTS: [Layout; 3] = [Layout::Bvh, Layout::Cpu4, Layout::Cpu8];
// (source file, receiver layout). Include BVH2 to packed conversion.
const CASES: [(usize, usize); 5] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2)];

#[repr(align(16))]
struct Records([u8; 192 * 32]);

struct Source {
    vertices: Records,
    indices: [[u32; 3]; 64],
}

impl Source {
    fn new() -> Self {
        let mut vertices = Records([0; 192 * 32]);
        for (vertex, record) in single_maintenance::mesh(0)
            .as_flattened()
            .iter()
            .zip(vertices.0.as_chunks_mut::<32>().0)
        {
            for (value, bytes) in vertex.iter().zip(record.as_chunks_mut::<4>().0) {
                bytes.copy_from_slice(&value.to_ne_bytes());
            }
        }
        for (i, record) in vertices.0.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            record[12..16].copy_from_slice(&(i as f32 + 0.5).to_ne_bytes());
        }
        Self {
            vertices,
            indices: std::array::from_fn(|i| std::array::from_fn(|j| ((63 - i) * 3 + j) as u32)),
        }
    }

    fn geometry(&self, indexed: bool) -> SingleGeometry<'_> {
        SingleGeometry {
            vertices: Some(&self.vertices.0),
            vertex_count: 192,
            vertex_stride: 32,
            indices: indexed.then_some(&self.indices),
            prim_count: 64,
        }
    }
}

fn snapshot(input: &mut &[u8], h: &SingleHandle, native: bool) {
    if native {
        inspect::check_loaded(input, h);
    } else {
        inspect::check(input, h);
    }
    settings::snapshot(input, h.get_settings().unwrap());
    let cost = h.sah_cost();
    status(input, cost.map(drop));
    if let Ok(value) = cost {
        assert_eq!(u64::from_ne_bytes(read(input)), value.to_bits())
    }
    for i in 0..64 {
        let mut ray = Ray::new(
            [(i % 8) as f32 + 0.25, (i / 8) as f32 + 0.25, 2.],
            [0., -0., -1.],
            if i % 3 == 0 { 1.5 } else { 3. },
        );
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            i32::from(h.is_occluded(&ray).unwrap())
        );
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            h.intersect(&mut ray).unwrap()
        );
        let hit = ray.hit;
        for field in [
            hit.t.to_bits(),
            hit.u.to_bits(),
            hit.v.to_bits(),
            hit.prim,
            hit.inst,
        ] {
            assert_eq!(u32::from_ne_bytes(read(input)), field);
        }
    }
}

fn disk_roundtrip(path: &Path, image: &[u8], layout: i32, kernel: CpuKernel) {
    std::fs::write(path, image).unwrap();
    let mut h = SingleHandle::new(layout).unwrap();
    h.set_kernel(kernel);
    h.load(path, None).unwrap();
    let before = h.info().unwrap();
    let saved = h.save_bytes().unwrap();
    h.save(path).unwrap();
    assert_eq!(std::fs::read(path).unwrap(), saved);
    h.load(path, None).unwrap();
    assert_eq!(h.info().unwrap(), before);
    std::fs::remove_file(path).unwrap();
}

fn build(source: &Source, indexed: bool, layout: i32, kernel: CpuKernel) -> SingleHandle<'_> {
    let mut h = SingleHandle::new(layout).unwrap();
    h.set_kernel(kernel);
    let mut s = h.settings();
    s.flags &= !BUILD_THREADED;
    s.optimize_iterations = 5;
    s.presplit_factor = 0.375;
    s.min_spatial_overlap = 0.015625;
    s.hq_leaf_prims = 3;
    s.hq_bins = 12;
    s.c_int = 1.25;
    s.c_trav = 1.5;
    h.set_settings(s).unwrap();
    h.build_strided(source.geometry(indexed), Quality::Default)
        .unwrap();
    h
}

pub fn write_sources(work: &str, kernel: CpuKernel) {
    let source = Source::new();
    for indexed in 0..2 {
        for (packed, layout) in LAYOUTS.into_iter().enumerate() {
            let tree = build(&source, indexed != 0, layout as i32, kernel);
            tree.save(Path::new(work).join(format!("rust-single-{indexed}-{packed}.cache")))
                .unwrap();
        }
    }
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let work = std::env::temp_dir().join(format!("tinybvh-single-protocol-{}", std::process::id()));
    std::fs::create_dir(&work).unwrap();
    let source = Source::new();
    for indexed in [false, true] {
        let images = [file(input), file(input), file(input)];
        let g = source.geometry(indexed);
        for (k, dst) in CASES {
            let layout = LAYOUTS[dst] as i32;
            let native = k == dst;
            let name = FILES[k];
            let image = images[k];
            let mut h = SingleHandle::new(layout).unwrap();
            h.set_kernel(kernel);
            status(input, h.save_bytes().map(drop));
            h.load_bytes(name, image, None).unwrap();
            snapshot(input, &h, native);
            if native {
                payload(image, &h.save_bytes().unwrap(), k != 0);
            }
            disk_roundtrip(&work.join(name), image, layout, kernel);
            status(
                input,
                h.load_bytes(
                    name,
                    image,
                    Some(SingleGeometry {
                        prim_count: 63,
                        ..g
                    }),
                ),
            );
            snapshot(input, &h, native);
            status(input, h.load("no-such-tinybvh-cache/file", None));
            snapshot(input, &h, native);
            h.load_bytes(name, image, Some(g)).unwrap();
            snapshot(input, &h, native);
            if dst == 0 {
                status(input, h.load_bytes(FILES[1], images[1], None));
                snapshot(input, &h, native);
                status(
                    input,
                    h.load_bytes(name, image, Some(source.geometry(!indexed))),
                );
                inspect::check(input, &h);
                settings::snapshot(input, h.get_settings().unwrap());
            }
        }
        for (k, dst) in CASES {
            let tree = build(&source, indexed, LAYOUTS[k] as i32, kernel);
            let image = tree.save_bytes().unwrap();
            cache_fields::compare(images[k], &image, 4, if k == 0 { "binary" } else { "cpu" });
            if k == 0 {
                payload(images[k], &image, false);
            } else {
                assert_eq!(images[k][..8], image[..8]);
                let SingleBuffer::Packed(lines) = tree.buffer(Buffer::Nodes).unwrap() else {
                    panic!()
                };
                let mut bytes = &images[k][8 + 832..];
                inspect::packed(&mut bytes, lines, LAYOUTS[k]);
                assert!(bytes.is_empty());
                assert_eq!(image.len(), 8 + 832 + 64 * lines.len());
                for (line, block) in lines.iter().zip(image[8 + 832..].as_chunks::<64>().0) {
                    assert_eq!(&line.0, block);
                }
            }
            let mut loaded = SingleHandle::new(LAYOUTS[dst] as i32).unwrap();
            loaded.set_kernel(kernel);
            loaded.load_bytes("rust.cache", &image, None).unwrap();
            snapshot(input, &loaded, k == dst);
        }
    }
    std::fs::remove_dir(work).unwrap();
}

// The second binary node is reserved. Packed reloads preserve all blocks.
pub(super) fn payload(expected: &[u8], actual: &[u8], cpu: bool) {
    assert_eq!(expected.len(), actual.len());
    assert_eq!(expected[..8], actual[..8]);
    if cpu {
        assert_eq!(expected[840..], actual[840..]);
    } else {
        assert_eq!(expected[408..440], actual[408..440]);
        assert_eq!(expected[472..], actual[472..]);
    }
}
