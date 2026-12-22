use super::{
    cache_fields,
    cache_protocol::{file, status},
    gpu_layouts::snapshot,
    read, settings, single_cache, single_maintenance, CpuKernel,
};
use std::path::Path;
use tinybvh_rust::c_api::*;

const SOURCES: [(Layout, &str); 5] = [
    (Layout::Bvh, "binary"),
    (Layout::Gpu4, "gpu4"),
    (Layout::Cw, "cw"),
    (Layout::Amd4, "amd"),
    (Layout::Amd8, "amd8"),
];
const DESTINATIONS: [Layout; 5] = [
    Layout::Gpu,
    Layout::Gpu4,
    Layout::Cw,
    Layout::Amd4,
    Layout::Amd8,
];

#[repr(align(16))]
struct Source {
    vertices: [u8; 192 * 16],
    faces: [[u32; 3]; 64],
}

impl Source {
    fn new() -> Self {
        let mut vertices = [0; 192 * 16];
        for (v, record) in single_maintenance::mesh(0)
            .as_flattened()
            .iter()
            .zip(vertices.as_chunks_mut::<16>().0)
        {
            for (x, bytes) in v.iter().zip(record.as_chunks_mut::<4>().0) {
                bytes.copy_from_slice(&x.to_ne_bytes());
            }
        }
        Self {
            vertices,
            faces: std::array::from_fn(|i| std::array::from_fn(|j| ((63 - i) * 3 + j) as u32)),
        }
    }
    fn geometry(&self, indexed: bool) -> SingleGeometry<'_> {
        SingleGeometry {
            vertices: Some(&self.vertices),
            vertex_count: 192,
            vertex_stride: 0,
            indices: indexed.then_some(&self.faces[..]),
            prim_count: 64,
        }
    }
}

fn build(layout: Layout, kernel: CpuKernel, g: SingleGeometry<'_>) -> SingleHandle<'_> {
    let mut h = SingleHandle::new(layout as i32).unwrap();
    h.set_kernel(kernel);
    let mut s = Settings::default();
    s.flags &= !BUILD_THREADED;
    s.hq_bins = 12;
    s.optimize_iterations = 7;
    s.c_trav = 1.5;
    s.c_int = 1.25;
    h.set_settings(s).unwrap();
    h.build_strided(g, Quality::Default).unwrap();
    h
}

pub fn write_sources(work: &str, kernel: CpuKernel) {
    let source = Source::new();
    for indexed in 0..2 {
        for (i, (layout, _)) in SOURCES.into_iter().enumerate() {
            build(layout, kernel, source.geometry(indexed != 0))
                .save(Path::new(work).join(format!("rust-gpu-{indexed}-{i}.cache")))
                .unwrap();
        }
    }
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let source = Source::new();
    for indexed in [false, true] {
        let g = source.geometry(indexed);
        for (i, (layout, mode)) in SOURCES.into_iter().enumerate() {
            let image = file(input);
            let saved = build(layout, kernel, g).save_bytes().unwrap();
            let (prefix, object) = cache_fields::compare(image, &saved, 4, mode);
            if i == 0 {
                single_cache::payload(image, &saved, false);
            } else {
                assert_eq!(&image[..prefix], &saved[..prefix]);
                let start = prefix + object;
                assert_eq!(&image[start..], &saved[start..], "{layout:?} payload");
            }
            // A binary file converts to all five layouts. Each wide file
            // reloads natively, preserving the original upload blocks.
            let targets = if i == 0 {
                &DESTINATIONS[..]
            } else {
                &DESTINATIONS[i..=i]
            };
            for &target in targets {
                let mut h = SingleHandle::new(target as i32).unwrap();
                h.set_kernel(kernel);
                let name = "gpu-protocol.cache";
                h.load_bytes(name, image, None).unwrap();
                snapshot(input, &h, 64);
                settings::snapshot(input, h.get_settings().unwrap());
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
                snapshot(input, &h, 8);
                h.load_bytes("rust.cache", &saved, Some(g)).unwrap();
                snapshot(input, &h, 64);
                settings::snapshot(input, h.get_settings().unwrap());
                status(input, h.optimize(1));
                assert_eq!(i32::from_ne_bytes(read(input)), h.layout_id(), "{target:?}");
            }
        }
    }
}
