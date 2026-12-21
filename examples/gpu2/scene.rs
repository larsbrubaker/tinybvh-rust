// TinyBVH gpu2 uses one compressed dragon and a grid of BLASInstance(1).
use tinybvh_rust::{BuildSettings, Bvh, CwBvh, Instance, Ray, Triangle, FAR};

pub const SCALE: f32 = 0.07;
pub const SIDE: usize = 15;
pub const COUNT: usize = SIDE * SIDE * SIDE;
pub const WIDTH: usize = 160;
pub const HEIGHT: usize = 90;

pub fn dragon(bytes: &[u8], threads: usize, precomputed: bool) -> CwBvh {
    let n = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
    assert_eq!(n, 871306);
    assert_eq!(bytes.len(), 4 + n * 48);
    let mesh: Vec<Triangle> = bytes[4..]
        .as_chunks::<48>()
        .0
        .iter()
        .map(|t| {
            std::array::from_fn(|v| {
                std::array::from_fn(|k| {
                    let at = v * 16 + k * 4;
                    f32::from_le_bytes(t[at..at + 4].try_into().unwrap()) * 1. + 0.
                })
            })
        })
        .collect();
    tinybvh_rust::CwFormat {
        precomputed,
        avx2_order: false,
    }
    .build(
        &mesh,
        BuildSettings {
            simd: None,
            threads,
            use_spatial_splits: true,
            ..Default::default()
        },
    )
}

fn position(i: usize) -> [f32; 3] {
    [
        (i / SIDE / SIDE) as f32,
        (i / SIDE % SIDE) as f32,
        (i % SIDE) as f32,
    ]
}
pub fn instances(dragon: &CwBvh) -> Vec<Instance<'_>> {
    (0..COUNT)
        .map(|i| {
            let [x, y, z] = position(i);
            Instance::from_cwbvh(
                dragon,
                [
                    SCALE, 0., 0., x, 0., SCALE, 0., y, 0., 0., SCALE, z, 0., 0., 0., 1.,
                ],
            )
        })
        .collect()
}

// Local probes cover every instance. The extra camera faces into the grid
// so its primary and bounded rays also cross multiple overlapping instances.
pub fn probes() -> (Vec<Ray>, Vec<Ray>) {
    let mut primary = Vec::with_capacity(COUNT + WIDTH * HEIGHT);
    let mut shadow = Vec::with_capacity(COUNT + WIDTH * HEIGHT);
    let mut add = |o, d, limit| {
        primary.push(Ray::new(o, d, FAR));
        shadow.push(Ray::new(o, d, limit));
    };
    for i in 0..COUNT {
        let [x, y, z] = position(i);
        add(
            [x + 0.01, y + 0.03, z - 0.41],
            [0.07, -0.04, 1.],
            if i % 2 == 1 { 0.4 } else { 0.7 },
        );
    }
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let u = (x as f32 + 0.5) / WIDTH as f32 - 0.5;
            let v = (y as f32 + 0.5) / HEIGHT as f32 - 0.5;
            add(
                [7., 7., -8.],
                [u * 2., -v * 1.125, 1.],
                8. + (x % 16) as f32,
            );
        }
    }
    (primary, shadow)
}

pub fn records(tree: &Bvh<'_>, threads: usize) -> Vec<[u32; 5]> {
    let (mut hits, shadows) = probes();
    tree.intersect_batch(&mut hits, threads);
    let blocked = tree.occluded_batch(&shadows, threads);
    hits.iter()
        .zip(blocked)
        .enumerate()
        .map(|(i, (r, b))| {
            let h = r.hit;
            if i < COUNT {
                assert_eq!(h.inst, i as u32);
            }
            // traverse_tlas.cl adds (instIdx << 24) even with INST_IDX_BITS=12.
            [
                h.t.to_bits(),
                h.u.to_bits(),
                h.v.to_bits(),
                h.packed_prim(8),
                u32::from(b),
            ]
        })
        .collect()
}
