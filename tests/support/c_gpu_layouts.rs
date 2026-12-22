use super::{cache_protocol::status, inspect, message, read, single_maintenance::mesh};
use tinybvh_rust::{c_api::*, CpuKernel, Ray};

fn buffers(input: &mut &[u8], h: &SingleHandle<'_>) {
    let layout = h.layout();
    for which in [Buffer::Nodes, Buffer::Triangles, Buffer::PrimIndices] {
        let code = i32::from_ne_bytes(read(input));
        let len = u64::from_ne_bytes(read(input));
        let data = match h.buffer(which) {
            Err(err) => {
                assert_eq!(code, err as i32, "{layout:?} {which:?}");
                assert_eq!(len, 0);
                message(input, &last_error());
                continue;
            }
            Ok(data) => data,
        };
        assert_eq!(code, 0, "{layout:?} {which:?}");
        assert_eq!(len, data.byte_len() as u64, "{layout:?} {which:?}");
        match data {
            SingleBuffer::GpuNodes(nodes) => {
                for (i, n) in nodes.iter().enumerate() {
                    assert_eq!(read(input), n.to_ne_bytes(), "GPU node {i}");
                }
            }
            SingleBuffer::DobbNodes(nodes) => {
                for (i, n) in nodes.iter().enumerate() {
                    assert_eq!(read(input), n.to_ne_bytes(), "DOBB node {i}");
                }
            }
            SingleBuffer::Blocks(blocks) => {
                for (i, b) in blocks.iter().enumerate() {
                    let words = std::array::from_fn(|_| u32::from_ne_bytes(read(input)));
                    assert_eq!(&words, b, "{layout:?} {which:?} block {i}");
                }
            }
            SingleBuffer::Vertices(vertices) => {
                for (i, v) in vertices.iter().enumerate() {
                    let words = std::array::from_fn(|_| u32::from_ne_bytes(read(input)));
                    assert_eq!(words, v.map(f32::to_bits), "ordered vertex {i}");
                }
            }
            SingleBuffer::PrimIndices(ids) => {
                for &id in ids {
                    assert_eq!(u32::from_ne_bytes(read(input)), id, "{layout:?} index");
                }
            }
            _ => panic!("unexpected {layout:?} {which:?} buffer"),
        }
    }
}

fn query(input: &mut &[u8], r: Result<i32, Code>) -> i32 {
    r.unwrap_or_else(|e| {
        message(input, &last_error());
        -(e as i32)
    })
}

pub(super) fn snapshot(input: &mut &[u8], h: &SingleHandle<'_>, rays: usize) {
    let info = h.info().unwrap();
    inspect::check_info(input, info, info.prim_count == 0);
    buffers(input, h);
    let cost = h.sah_cost();
    status(input, cost.map(drop));
    if let Ok(cost) = cost {
        assert_eq!(
            u64::from_ne_bytes(read(input)),
            cost.to_bits(),
            "{info:?} SAH"
        );
    }
    for i in 0..rays {
        let mut r = Ray::new(
            [
                (i % 16) as f32 * 0.5 + 0.125,
                (i / 16) as f32 * 0.5 + 0.125,
                3.,
            ],
            [-0., 0., -1.],
            if i % 5 != 0 { 4. } else { 2.5 },
        );
        let shadow = query(input, h.is_occluded(&r).map(i32::from));
        let steps = query(input, h.intersect(&mut r));
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            shadow,
            "{info:?} ray {i} shadow"
        );
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            steps,
            "{info:?} ray {i} steps"
        );
        let hit = r.hit;
        for field in [
            hit.t.to_bits(),
            hit.u.to_bits(),
            hit.v.to_bits(),
            hit.prim,
            hit.inst,
        ] {
            assert_eq!(
                u32::from_ne_bytes(read(input)),
                field,
                "{info:?} ray {i} {hit:?}"
            );
        }
    }
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let triangles = mesh(0);
    let vertices = triangles.as_flattened();
    let faces: [[u32; 3]; 64] =
        std::array::from_fn(|i| std::array::from_fn(|j| ((63 - i) * 3 + j) as u32));
    #[repr(align(16))]
    struct Records([u8; 192 * 32]);
    let mut records = Records([0; 192 * 32]);
    for (v, record) in vertices.iter().zip(records.0.as_chunks_mut::<32>().0) {
        for (x, bytes) in v.iter().zip(record.as_chunks_mut::<4>().0) {
            bytes.copy_from_slice(&x.to_ne_bytes());
        }
    }
    for layout in [
        Layout::Gpu,
        Layout::Gpu4,
        Layout::Cw,
        Layout::Amd4,
        Layout::Amd8,
        Layout::Dobb,
    ] {
        for mode in 0..4 {
            let mut h = SingleHandle::new(layout as i32).unwrap();
            h.set_kernel(kernel);
            if mode == 0 {
                snapshot(input, &h, 1);
                status(input, h.optimize(2));
                status(input, h.refit(&triangles));
            }
            let mut s = Settings::default();
            s.flags &= !BUILD_THREADED;
            s.c_trav = 1.5;
            s.c_int = 1.25;
            s.hq_bins = 12;
            h.set_settings(s).unwrap();
            let g = SingleGeometry {
                vertices: Some(&records.0),
                vertex_count: 192,
                vertex_stride: 32,
                indices: (mode == 3).then_some(&faces[..]),
                prim_count: 64,
            };
            macro_rules! build {
                ($q:expr) => {
                    match mode {
                        0 => h.build(&triangles, $q),
                        1 => h.build_indexed(vertices, &faces, $q),
                        _ => h.build_strided(g, $q),
                    }
                };
            }
            build!(Quality::Default).unwrap();
            snapshot(input, &h, 256);
            status(input, build!(Quality::Quick));
            status(
                input,
                match mode {
                    0 => h.refit(&triangles),
                    1 => h.refit_indexed(vertices, &faces),
                    _ => h.refit_strided(g),
                },
            );
            status(input, h.optimize(2));
            snapshot(input, &h, 256);
            status(input, build!(Quality::High));
            snapshot(input, &h, 256);
            if mode == 0 && matches!(layout, Layout::Gpu | Layout::Dobb) {
                status(input, h.save_bytes().map(drop));
                status(input, h.load("no-such-layout-dir/path", None));
            }
        }
    }
    for flag in [BUILD_SPATIAL_SPLITS, BUILD_PRESPLIT, 0] {
        let mut h = SingleHandle::new(Layout::Dobb as i32).unwrap();
        h.set_kernel(kernel);
        let mut s = Settings::default();
        s.flags |= flag;
        h.set_settings(s).unwrap();
        let count = if flag == 0 { 1 } else { 64 };
        status(input, h.build(&triangles[..count], Quality::Default));
        assert_eq!(i32::from_ne_bytes(read(input)), h.layout_id());
        status(input, h.refit(&triangles));
    }
}
