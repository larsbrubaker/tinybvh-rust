use super::{inspect, maintenance, message, read, settings, CpuKernel, Ray};
use std::path::Path;
use tinybvh_rust::c_api::*;

const FILES: [&str; 2] = ["double-protocol.bvh", "double-protocol.cpu"];

#[repr(align(8))]
struct Records([u8; 192 * 32]);

struct Source {
    vertices: Records,
    indices: [[u64; 3]; 64],
}

impl Source {
    fn new() -> Self {
        let mut vertices = Records([0; 192 * 32]);
        for (vertex, record) in maintenance::mesh(0)
            .as_flattened()
            .iter()
            .zip(vertices.0.as_chunks_mut::<32>().0)
        {
            for (value, bytes) in vertex.iter().zip(record.as_chunks_mut::<8>().0) {
                bytes.copy_from_slice(&value.to_ne_bytes());
            }
        }
        Self {
            vertices,
            indices: std::array::from_fn(|i| std::array::from_fn(|j| ((63 - i) * 3 + j) as u64)),
        }
    }

    fn geometry(&self, indexed: bool) -> DoubleGeometry<'_> {
        DoubleGeometry {
            vertices: Some(&self.vertices.0),
            vertex_count: 192,
            vertex_stride: 32,
            indices: indexed.then_some(&self.indices),
            prim_count: 64,
        }
    }
}

pub(super) fn status(input: &mut &[u8], r: Result<(), Code>) {
    assert_eq!(
        u32::from_ne_bytes(read(input)),
        r.err().unwrap_or(Code::Success) as u32,
        "{}",
        last_error()
    );
    if r.is_err() {
        message(input, &last_error())
    }
}

fn snapshot(input: &mut &[u8], h: &DoubleHandle) {
    inspect::check(input, h);
    settings::snapshot(input, h.get_settings().unwrap());
    let cost = h.sah_cost();
    status(input, cost.map(drop));
    if let Ok(value) = cost {
        assert_eq!(u64::from_ne_bytes(read(input)), value.to_bits())
    }
    for i in 0..64 {
        let mut ray = Ray::new(
            [(i % 8) as f64 + 0.25, (i / 8) as f64 + 0.25, 2.],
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
            assert_eq!(u64::from_ne_bytes(read(input)), field);
        }
    }
}

pub(super) fn file<'a>(input: &mut &'a [u8]) -> &'a [u8] {
    let n = usize::try_from(u64::from_ne_bytes(read(input))).unwrap();
    let (image, rest) = input.split_at(n);
    *input = rest;
    image
}

use super::cache_fields;

// Compare the 12-byte
// prefix and payload, skipping only the reserved second binary node.
fn payload(expected: &[u8], actual: &[u8], cpu: bool) {
    assert_eq!(expected.len(), actual.len());
    assert_eq!(&expected[..12], &actual[..12]);
    let start = 12 + if cpu { 1000 } else { 464 };
    let offset = if cpu {
        start
    } else {
        assert_eq!(&expected[start..start + 64], &actual[start..start + 64]);
        start + 128
    };
    assert_eq!(&expected[offset..], &actual[offset..]);
}

fn disk_roundtrip(path: &Path, image: &[u8], layout: i32, kernel: CpuKernel) {
    std::fs::write(path, image).unwrap();
    let mut h = DoubleHandle::new(layout).unwrap();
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

fn build(source: &Source, indexed: bool, layout: i32, kernel: CpuKernel) -> DoubleHandle<'_> {
    let mut h = DoubleHandle::new(layout).unwrap();
    h.set_kernel(kernel);
    let mut s = h.settings();
    s.flags &= !BUILD_THREADED;
    s.optimize_iterations = 5;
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
        for packed in 0..2 {
            let tree = build(&source, indexed != 0, 101 + packed, kernel);
            tree.save(Path::new(work).join(format!("rust-double-{indexed}-{packed}.cache")))
                .unwrap();
        }
    }
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let work = std::env::temp_dir().join(format!("tinybvh-protocol-{}", std::process::id()));
    std::fs::create_dir(&work).unwrap();
    let source = Source::new();
    for indexed in [false, true] {
        let images = [file(input), file(input)];
        let g = source.geometry(indexed);
        for mode in 0..3 {
            let layout = if mode == 0 { 101 } else { 102 };
            let k = usize::from(mode == 1);
            let name = FILES[k];
            let image = images[k];
            let mut h = DoubleHandle::new(layout).unwrap();
            h.set_kernel(kernel);
            status(input, h.save_bytes().map(drop));
            h.load_bytes(name, image, None).unwrap();
            snapshot(input, &h);
            if mode != 2 {
                payload(image, &h.save_bytes().unwrap(), mode == 1);
            }
            disk_roundtrip(&work.join(name), image, layout, kernel);
            status(
                input,
                h.load_bytes(
                    name,
                    image,
                    Some(DoubleGeometry {
                        prim_count: 63,
                        ..g
                    }),
                ),
            );
            snapshot(input, &h);
            status(input, h.load("no-such-tinybvh-cache/file", None));
            snapshot(input, &h);
            h.load_bytes(name, image, Some(g)).unwrap();
            snapshot(input, &h);
            if mode == 0 {
                status(input, h.load_bytes(FILES[1], images[1], None));
                snapshot(input, &h);
                status(
                    input,
                    h.load_bytes(name, image, Some(source.geometry(!indexed))),
                );
                inspect::check(input, &h);
                settings::snapshot(input, h.get_settings().unwrap());
            }
        }
        for mode in 0..3 {
            let packed = mode == 1;
            let image = build(&source, indexed, if packed { 102 } else { 101 }, kernel)
                .save_bytes()
                .unwrap();
            cache_fields::compare(
                images[usize::from(packed)],
                &image,
                8,
                if packed { "cpu" } else { "binary" },
            );
            payload(images[usize::from(packed)], &image, packed);
            let mut loaded = DoubleHandle::new(if mode == 0 { 101 } else { 102 }).unwrap();
            loaded.set_kernel(kernel);
            loaded.load_bytes("rust.cache", &image, None).unwrap();
            snapshot(input, &loaded);
        }
    }
    std::fs::remove_dir(work).unwrap();
}
