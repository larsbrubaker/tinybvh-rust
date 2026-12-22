use super::{read, CpuKernel};
use tinybvh_rust::{c_api::*, Ray, Triangle};

#[path = "c_single_inspect.rs"]
pub(super) mod inspect;

fn hit(input: &mut &[u8], ray: Ray, i: usize) {
    let hit = ray.hit;
    for field in [
        hit.t.to_bits(),
        hit.u.to_bits(),
        hit.v.to_bits(),
        hit.prim,
        hit.inst,
    ] {
        assert_eq!(u32::from_ne_bytes(read(input)), field, "hit {i} {hit:?}");
    }
}

fn bundle(input: &mut &[u8], h: &SingleHandle<'_>) {
    let mut rays: [Ray; 64] = std::array::from_fn(|i| {
        Ray::new(
            [(i % 8) as f32 + 0.125, (i / 8) as f32 + 0.125, 2.],
            [-0., 0., -1.],
            if i % 3 == 0 { 1.5 } else { 4. },
        )
    });
    let mut flags = [false; 64];
    let shadow = h.is_occluded_bundle(&rays, &mut flags).unwrap();
    let cost = h.intersect_bundle(&mut rays).unwrap();
    assert_eq!(i32::from_ne_bytes(read(input)), shadow);
    assert_eq!(i32::from_ne_bytes(read(input)), cost);
    assert_eq!(read(input), flags.map(u8::from));
    for (i, ray) in rays.into_iter().enumerate() {
        hit(input, ray, i);
    }
}

pub fn check(input: &mut &[u8], kernel: CpuKernel, status: impl Fn(&mut &[u8], i32)) {
    let check_code = |input: &mut &[u8], r: Result<(), Code>| {
        status(input, r.err().unwrap_or(Code::Success) as i32)
    };
    let mesh: [Triangle; 64] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            [
                (i % 8 + usize::from(j == 1)) as f32,
                (i / 8 + usize::from(j == 2)) as f32,
                (i % 7) as f32 * 0.125,
            ]
        })
    });
    let vertices = mesh.as_flattened();
    let faces: [[u32; 3]; 64] =
        std::array::from_fn(|i| std::array::from_fn(|j| ((63 - i) * 3 + j) as u32));
    #[repr(align(16))]
    struct Records([u8; 194 * 32]);
    let mut records = Records([0; 194 * 32]);
    for (v, record) in vertices.iter().zip(records.0.as_chunks_mut::<32>().0) {
        for (x, bytes) in v.iter().zip(record.as_chunks_mut::<4>().0) {
            bytes.copy_from_slice(&x.to_ne_bytes());
        }
    }
    for layout in [Layout::Bvh, Layout::Cpu4, Layout::Cpu8] {
        let layout = layout as i32;
        let mut h = SingleHandle::new(layout).unwrap();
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
        let mut g = SingleGeometry {
            vertices: Some(&records.0),
            vertex_count: 194,
            vertex_stride: 32,
            ..Default::default()
        };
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
                if h.layout() == Layout::Cpu4 {
                    bundle(input, &h);
                }
                for i in 0..256 {
                    let mut ray = Ray::new(
                        [
                            (i % 16) as f32 * 0.5 + 0.125,
                            (i / 16) as f32 * 0.5 + 0.125,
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
                    hit(input, ray, i);
                }
            }
        }
    }
}
