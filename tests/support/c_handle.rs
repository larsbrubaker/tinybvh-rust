use super::{read, CpuKernel, Ray, Triangle};
use std::sync::{Arc, Mutex};
use tinybvh_rust::c_api::*;

#[path = "c_build_alloc.rs"]
mod build_alloc;
#[path = "cache_fields.rs"]
mod cache_fields;
#[path = "c_cache_protocol.rs"]
pub(super) mod cache_protocol;
#[path = "c_config.rs"]
mod config;
#[path = "c_create_alloc.rs"]
mod create_alloc;
#[path = "c_error_bytes.rs"]
mod error_bytes;
#[path = "c_gpu_cache.rs"]
pub(super) mod gpu_cache;
#[path = "c_gpu_layouts.rs"]
mod gpu_layouts;
#[path = "c_inspect.rs"]
mod inspect;
#[path = "c_inst_idx.rs"]
mod inst_idx;
#[path = "c_invalid_bundle.rs"]
mod invalid_bundle;
#[path = "c_invalid_ray.rs"]
mod invalid_ray;
#[path = "c_maintenance.rs"]
mod maintenance;
#[path = "c_nested.rs"]
mod nested;
#[path = "c_settings.rs"]
mod settings;
#[path = "c_single_build.rs"]
mod single_build;
#[path = "c_single_cache.rs"]
pub(super) mod single_cache;
#[path = "c_single_custom.rs"]
mod single_custom;
#[path = "c_single_invalid.rs"]
mod single_invalid;
#[path = "c_single_maintenance.rs"]
mod single_maintenance;
#[path = "c_single_tlas.rs"]
mod single_tlas;
#[path = "c_tlas_alloc.rs"]
mod tlas_alloc;
#[path = "c_tlas_protocol.rs"]
mod tlas_protocol;

fn message(input: &mut &[u8], expected: &str) {
    let end = input.iter().position(|x| *x == 0).unwrap();
    assert_eq!(std::str::from_utf8(&input[..end]).unwrap(), expected);
    *input = &input[end + 1..];
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    config::check(input, kernel);
    for i in 0..=11 {
        message(input, result_string(i));
    }
    let calls = Arc::new(Mutex::new(Vec::new()));
    let handler = calls.clone();
    assert!(set_error_callback(Some(Arc::new(move |code, text| {
        assert_eq!(last_error(), text);
        handler.lock().unwrap().push((code, text.to_owned()));
    })))
    .is_none());
    let status = |input: &mut &[u8], value: i32| {
        let mut events = calls.lock().unwrap();
        assert_eq!(events.len(), usize::from(value != 0));
        for (code, text) in events.drain(..) {
            assert_eq!(i32::from_ne_bytes(read(input)), code as i32);
            message(input, &text);
        }
        assert_eq!(i32::from_ne_bytes(read(input)), value);
        message(input, &last_error());
    };
    let check_code = |input: &mut &[u8], r: Result<(), Code>| {
        status(input, r.err().unwrap_or(Code::Success) as i32)
    };
    check_code(input, DoubleHandle::new(100).map(drop));
    let mesh: [Triangle; 64] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            [
                (i % 8 + usize::from(j == 1)) as f64,
                (i / 8 + usize::from(j == 2)) as f64,
                (i % 7) as f64 * 0.125,
            ]
        })
    });
    let vertices = mesh.as_flattened();
    let faces: [[u64; 3]; 64] =
        std::array::from_fn(|i| std::array::from_fn(|j| ((63 - i) * 3 + j) as u64));
    let mut bad = faces;
    bad[34][2] = u64::MAX;
    #[repr(align(8))]
    struct Records([u8; 194 * 32]);
    let mut records = Records([0; 194 * 32]);
    for (v, record) in vertices.iter().zip(records.0.as_chunks_mut::<32>().0) {
        for (x, bytes) in v.iter().zip(record.as_chunks_mut::<8>().0) {
            bytes.copy_from_slice(&x.to_ne_bytes());
        }
    }
    for layout in [101, 102] {
        let mut h = DoubleHandle::new(layout).unwrap();
        status(input, 0);
        assert_eq!(i32::from_ne_bytes(read(input)), h.layout() as i32);
        h.set_kernel(kernel);
        inspect::check_fresh(input, &h);
        let mut r = Ray::new([0., 0., 2.], [0., 0., -1.], 4.);
        status(input, -(h.intersect(&mut r).unwrap_err() as i32));
        status(input, -(h.is_occluded(&r).unwrap_err() as i32));
        check_code(input, h.sah_cost().map(drop));
        let mut s = Settings::default();
        s.flags &= !BUILD_THREADED;
        s.c_trav = 1.5;
        s.c_int = 1.25;
        s.hq_bins = 12;
        check_code(input, h.set_settings(s));
        check_code(input, h.set_settings(Settings { hq_bins: 1, ..s }));
        assert_eq!(h.settings(), s);
        check_code(input, h.build(&[], Quality::Default));
        check_code(input, h.build_indexed(&[], &[], Quality::Default));
        check_code(input, h.build_indexed(vertices, &bad, Quality::Quick));
        let mut g = DoubleGeometry::default();
        check_code(input, h.build_strided(g, Quality::Default));
        g.vertices = Some(&records.0[1..]);
        check_code(input, h.build_strided(g, Quality::Default));
        g.vertices = Some(&records.0);
        g.vertex_stride = 25;
        check_code(input, h.build_strided(g, Quality::Default));
        g.vertex_stride = 32;
        g.vertex_count = 194;
        g.prim_count = 65;
        check_code(input, h.build_strided(g, Quality::Default));
        for mode in 0..5 {
            let indexed = mode % 2 == 1;
            g.indices = indexed.then_some(&faces[..]);
            g.prim_count = if mode == 2 { 0 } else { 57 };
            for q in [Quality::Default, Quality::High, Quality::Quick] {
                check_code(
                    input,
                    if mode >= 2 {
                        h.build_strided(g, q)
                    } else if indexed {
                        h.build_indexed(vertices, &faces, q)
                    } else {
                        h.build(&mesh, q)
                    },
                );
                inspect::check(input, &h);
                let cost = h.sah_cost().unwrap();
                status(input, 0);
                assert_eq!(
                    f64::from_ne_bytes(read(input)).to_bits(),
                    cost.to_bits(),
                    "SAH {layout} {indexed} {q:?}"
                );
                for i in 0..256 {
                    let mut ray = Ray::new(
                        [
                            (i % 16) as f64 * 0.5 + 0.125,
                            (i / 16) as f64 * 0.5 + 0.125,
                            2.,
                        ],
                        [-0., 0., -1.],
                        if i % 5 == 0 { 1.5 } else { 4. },
                    );
                    assert_eq!(
                        i32::from_ne_bytes(read(input)),
                        i32::from(h.is_occluded(&ray).unwrap())
                    );
                    assert_eq!(
                        i32::from_ne_bytes(read(input)),
                        h.intersect(&mut ray).unwrap(),
                        "{layout} {indexed} {q:?} {i}"
                    );
                    let hit = ray.hit;
                    for field in [
                        hit.t.to_bits(),
                        hit.u.to_bits(),
                        hit.v.to_bits(),
                        hit.prim,
                        hit.inst,
                    ] {
                        assert_eq!(
                            u64::from_ne_bytes(read(input)),
                            field,
                            "{layout} {indexed} {q:?} {i}"
                        );
                    }
                }
            }
        }
    }
    single_build::check(input, kernel, status);
    assert!(set_error_callback(None).is_some());
    error_bytes::check(input);
    tlas_alloc::check(input);
    create_alloc::check(input);
    build_alloc::check(input);
    settings::check(input);
    maintenance::check(input, kernel);
    discard(input, kernel, &mesh);
    cache_protocol::check(input, kernel);
    tlas_protocol::check(input, kernel);
    single_invalid::check(input, kernel);
    single_maintenance::check(input, kernel);
    single_cache::check(input, kernel);
    single_tlas::check(input, kernel);
    single_custom::check(input, kernel);
    gpu_layouts::check(input, kernel);
    gpu_cache::check(input, kernel);
    invalid_ray::check(input, kernel);
    invalid_bundle::check(input, kernel);
    nested::check(input, kernel);
    inst_idx::check(input, kernel);
    rejected_refits(&mesh);
    checked_buffers();
}

fn discard(input: &mut &[u8], kernel: CpuKernel, mesh: &[Triangle]) {
    let status = |input: &mut &[u8], value: i32| {
        assert_eq!(i32::from_ne_bytes(read(input)), value, "{}", last_error());
        message(input, &last_error());
    };
    let check_code = |input: &mut &[u8], r: Result<(), Code>| {
        status(input, r.err().unwrap_or(Code::Success) as i32)
    };
    let mut h = DoubleHandle::new(102).unwrap();
    h.set_kernel(kernel);
    let mut s = h.settings();
    s.flags |= BUILD_DISCARD_INTERMEDIATES;
    h.set_settings(s).unwrap();
    h.build(mesh, Quality::Default).unwrap();
    inspect::check(input, &h);
    check_code(input, h.sah_cost().map(drop));
    check_code(input, h.refit(mesh));
    let mut r = Ray::new([0.25, 0.25, 2.], [0., 0., -1.], 4.);
    status(input, h.intersect(&mut r).unwrap());
    check_code(input, h.optimize(2));
    assert_eq!(h.layout_id(), 0);
    check_code(input, h.optimize(2));
    check_code(input, h.refit(mesh));
    check_code(input, h.sah_cost().map(drop));
    status(input, -(h.intersect(&mut r).unwrap_err() as i32));
    status(input, -(h.is_occluded(&r).unwrap_err() as i32));
    check_code(input, h.build(mesh, Quality::Default));
    check_code(input, h.set_settings(s));
    check_code(input, h.get_settings().map(drop));
    check_code(input, h.info().map(drop));
    check_code(input, h.buffer(Buffer::Nodes).map(drop));
}

// These bounds checks require Rust slice lengths, absent from the C API.
// Run inside check() after the global callback is uninstalled.
fn checked_buffers() {
    #[repr(align(8))]
    struct Bytes([u8; 72]);
    let bytes = Bytes([0; 72]);
    let mut h = DoubleHandle::new(101).unwrap();
    let mut g = DoubleGeometry {
        vertices: Some(&bytes.0[..71]),
        vertex_count: 3,
        ..Default::default()
    };
    assert_eq!(
        h.build_strided(g, Quality::Default),
        Err(Code::InvalidArgument)
    );
    g.vertex_count = usize::MAX;
    assert_eq!(
        h.build_strided(g, Quality::Default),
        Err(Code::InvalidArgument)
    );
    g.indices = Some(&[[0, 1, 2]]);
    g.prim_count = 2;
    assert_eq!(
        h.build_strided(g, Quality::Default),
        Err(Code::InvalidArgument)
    );
    let mut s = h.settings();
    s.hq_bins = 128;
    s.flags |= BUILD_HQ_ODD_EVEN;
    h.set_settings(s).unwrap();
    assert_eq!(
        h.build(&[[[0.; 3]; 3]], Quality::High),
        Err(Code::InvalidArgument)
    );
    assert_eq!(h.sah_cost(), Err(Code::NotBuilt));
}

fn rejected_refits(mesh: &[Triangle]) {
    let bad = [[0, 1, u64::MAX]; 64];
    for layout in [101, 102] {
        let mut tree = DoubleHandle::new(layout).unwrap();
        tree.build(mesh, Quality::Default).unwrap();
        let before = tree.info().unwrap();
        let mut ray = Ray::new([0.25, 0.25, 2.], [0., 0., -1.], 4.);
        let mut original = ray;
        let cost = tree.intersect(&mut original).unwrap();
        assert_eq!(tree.refit(&mesh[..63]), Err(Code::InvalidArgument));
        assert_eq!(
            tree.refit_indexed(mesh.as_flattened(), &bad),
            Err(Code::InvalidArgument)
        );
        assert_eq!(
            tree.refit_strided(DoubleGeometry::default()),
            Err(Code::InvalidArgument)
        );
        assert_eq!(tree.info().unwrap(), before);
        assert_eq!(tree.intersect(&mut ray).unwrap(), cost);
        assert_eq!(ray, original);
    }
}
