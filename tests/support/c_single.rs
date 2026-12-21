// Single precision records from the pinned plain-C tests. The same fixture
// supplies the input vertices to the double-precision driver.
use super::read;
use tinybvh_rust::{
    BuildSettings, Bvh, CpuBvh, CpuKernel, CustomGeometry, CwFormat, DobbBvh, DynamicCpuBvh,
    Gpu4Bvh, GpuBvh, Hit, Instance, Ray, SimdBuilder, Triangle, Vec3, FAR,
};

fn ray(input: &mut &[u8]) -> Ray {
    let mut vec3 = || std::array::from_fn(|_| f32::from_ne_bytes(read(input)));
    Ray::new(vec3(), vec3(), FAR)
}

fn hit(input: &mut &[u8], h: Hit, label: &str, i: usize) {
    for (key, value) in [
        ("t", h.t.to_bits()),
        ("u", h.u.to_bits()),
        ("v", h.v.to_bits()),
        ("prim", h.prim),
        ("inst", h.inst),
    ] {
        assert_eq!(
            value,
            u32::from_ne_bytes(read(input)),
            "{label} ray {i} {key}"
        );
    }
}

fn queries(input: &mut &[u8], label: &str, n: usize, query: impl Fn(&mut Ray) -> (bool, i32)) {
    for i in 0..n {
        let mut r = ray(input);
        let (shadow, cost) = query(&mut r);
        assert_eq!(
            i32::from(shadow),
            i32::from_ne_bytes(read(input)),
            "{label} ray {i} shadow"
        );
        assert_eq!(
            cost,
            i32::from_ne_bytes(read(input)),
            "{label} ray {i} cost"
        );
        hit(input, r.hit, label, i);
        assert_eq!(shadow, r.hit.t < FAR, "{label} ray {i}");
    }
}

macro_rules! trace {
    ($input:expr,$label:expr,$n:expr,$tree:expr) => {{
        let tree = &$tree;
        queries($input, $label, $n, |r| {
            (tree.is_occluded(r), tree.intersect(r))
        });
    }};
}

fn packet(input: &mut &[u8], label: &str, query: impl FnOnce(&mut [Ray; 64]) -> i32) {
    let mut rays = std::array::from_fn(|_| ray(input));
    assert_eq!(
        query(&mut rays),
        i32::from_ne_bytes(read(input)),
        "{label} cost"
    );
    for (i, r) in rays.into_iter().enumerate() {
        hit(input, r.hit, label, i);
    }
}

pub fn compare(input: &mut &[u8], kernel: CpuKernel, source: &[tinybvh_rust::double::Triangle]) {
    let settings = BuildSettings {
        simd: match kernel {
            CpuKernel::Scalar | CpuKernel::Sse42 => None,
            CpuKernel::Avx2 => Some(SimdBuilder::Avx),
            CpuKernel::Neon => Some(SimdBuilder::Neon),
        },
        ..Default::default()
    };
    let mesh: Vec<Triangle> = source
        .iter()
        .map(|tri| tri.map(|v| v.map(|x| x as f32)))
        .collect();
    let moved: Vec<_> = mesh
        .iter()
        .map(|t| t.map(|[x, y, z]| [x + 1., y, z]))
        .collect();
    let mut binary = Bvh::build_configured(&mesh, settings);
    let mut four = DynamicCpuBvh::<4>::build(&mesh, settings);
    let mut eight = DynamicCpuBvh::<8>::build(&mesh, settings);
    four.set_kernel(kernel);
    eight.set_kernel(kernel);
    binary.refit(&moved);
    four.refit(&moved);
    eight.refit(&moved);
    trace!(input, "refit binary", 3000, binary);
    trace!(input, "refit four", 3000, four.packed());
    trace!(input, "refit eight", 3000, eight.packed());

    // test_tlas and test_bundle_bvh4 use fresh, unshifted geometry.
    let binary = Bvh::build_configured(&mesh, settings);
    let mut eight = CpuBvh::<8>::build_configured(&mesh, settings);
    eight.set_kernel(kernel);
    let translate = |x| {
        [
            1., 0., 0., x, 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ]
    };
    let instances = [
        Instance::from_cpu8(&eight, translate(100.)),
        Instance::new(&binary, translate(-100.)),
    ];
    let tlas = Bvh::build_instances(&instances);
    trace!(input, "mixed TLAS", 6000, tlas);
    packet(input, "TLAS bundle", |rays| {
        if kernel == CpuKernel::Avx2 {
            tlas.intersect_bundle_avx2(rays)
        } else {
            tlas.intersect_bundle(rays)
        }
    });
    let rays = std::array::from_fn(|_| ray(input));
    let mut flags = [false; 64];
    let cost = if kernel == CpuKernel::Avx2 {
        tlas.is_occluded_bundle_avx2(&rays, &mut flags)
    } else {
        tlas.is_occluded_bundle(&rays, &mut flags)
    };
    assert_eq!(cost, i32::from_ne_bytes(read(input)));
    assert_eq!(flags.map(u8::from), read(input));
    let mut four = CpuBvh::<4>::build_configured(&mesh, settings);
    four.set_kernel(kernel);
    packet(input, "BVH4 bundle", |rays| four.intersect_bundle(rays));

    let spheres = Spheres(std::array::from_fn(|_| {
        std::array::from_fn(|_| f32::from_ne_bytes(read(input)))
    }));
    let custom = Bvh::build_custom(&spheres);
    trace!(input, "custom", 3000, custom);
    let boxes: Vec<_> = (0..64)
        .map(|i| {
            let (lo, hi) = spheres.bounds(i);
            [lo, hi]
        })
        .collect();
    let attached = Bvh::build_aabb(&boxes).with_custom_geometry(&spheres);
    trace!(input, "explicit bounds", 1, attached);
    trace!(input, "triangles after custom", 3000, binary);
    layouts(input, kernel, settings, &mesh);
    // test_context removes all thread pool hooks.
    let mut serial = CpuBvh::<8>::build_configured(
        &mesh,
        BuildSettings {
            threads: 1,
            ..settings
        },
    );
    serial.set_kernel(kernel);
    trace!(input, "serial context", 3000, serial);
    caches(input, kernel, &mesh, settings);
    if !cfg!(debug_assertions) {
        threaded(input, kernel, settings);
    }
    // Upstream test_errors continues to trace the original BVH8 after
    // an invalid NaN ray and a fatal build on a separate DOBB handle.
    let mut recovered = CpuBvh::<8>::build_configured(&mesh, settings);
    recovered.set_kernel(kernel);
    trace!(input, "BVH8 after fatal errors", 3000, recovered);
}

#[derive(Debug)]
struct Spheres([[f32; 4]; 64]);
impl CustomGeometry for Spheres {
    fn primitive_count(&self) -> usize {
        self.0.len()
    }
    fn bounds(&self, id: u32) -> (Vec3, Vec3) {
        let [x, y, z, r] = self.0[id as usize];
        ([x - r, y - r, z - r], [x + r, y + r, z + r])
    }
    fn intersect(&self, ray: &Ray, id: u32) -> Option<Hit> {
        let sphere = self.0[id as usize];
        let oc = std::array::from_fn(|i| ray.origin[i] - sphere[i]);
        let dot = |a: Vec3, b: Vec3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let a = dot(ray.direction, ray.direction);
        let b = dot(oc, ray.direction);
        let c = dot(oc, oc) - sphere[3] * sphere[3];
        let disc = b * b - a * c;
        if disc < 0. {
            return None;
        }
        let t = (-b - disc.sqrt()) / a;
        (t > 0. && t < ray.hit.t).then_some(Hit {
            t,
            prim: id,
            ..ray.hit
        })
    }
}

fn layouts(input: &mut &[u8], kernel: CpuKernel, default: BuildSettings, mesh: &[Triangle]) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for _ in mesh.as_flattened() {
        indices.push(u32::from_ne_bytes(read(input)));
        vertices.push(std::array::from_fn(|_| f32::from_ne_bytes(read(input))));
    }
    let faces = indices.as_chunks::<3>().0;
    for (id, &p) in indices.iter().enumerate() {
        assert_eq!(vertices[p as usize], mesh.as_flattened()[id])
    }
    for name in ["BVH", "GPU", "CPU4", "GPU4", "CPU8", "CWBVH", "DOBB"] {
        for pass in 0..3 {
            if name == "DOBB" && pass == 1 {
                continue;
            }
            let settings = BuildSettings {
                use_spatial_splits: pass == 1,
                ..default
            };
            let label = format!("{kernel:?} {name} pass {pass}");
            macro_rules! build {
                ($ty:ty) => {
                    if pass == 2 {
                        <$ty>::build_indexed_configured(&vertices, faces, settings)
                    } else {
                        <$ty>::build_configured(mesh, settings)
                    }
                };
            }
            macro_rules! check {
                ($tree:expr) => {
                    trace!(input, &label, 3000, $tree)
                };
            }
            match name {
                "BVH" => check!(build!(Bvh)),
                "GPU" => check!(build!(GpuBvh)),
                "CPU4" => {
                    let mut tree = build!(CpuBvh<4>);
                    tree.set_kernel(kernel);
                    check!(tree)
                }
                "GPU4" => check!(build!(Gpu4Bvh)),
                "CPU8" => {
                    let mut tree = build!(CpuBvh<8>);
                    tree.set_kernel(kernel);
                    check!(tree)
                }
                "CWBVH" => {
                    let fmt = CwFormat {
                        avx2_order: kernel == CpuKernel::Avx2,
                        precomputed: false,
                    };
                    check!(if pass == 2 {
                        fmt.build_indexed(&vertices, faces, settings)
                    } else {
                        fmt.build(mesh, settings)
                    })
                }
                "DOBB" => check!(DobbBvh::from_bvh(build!(Bvh), false)),
                _ => unreachable!(),
            }
        }
    }
}

// test_threaded repeats the builds under the default and counting contexts.
// Carry the actual post-refit vertices into the next pass. Adding and then
// subtracting two in binary32 does not always restore the input bits.
fn threaded(input: &mut &[u8], kernel: CpuKernel, settings: BuildSettings) {
    assert_eq!(u32::from_ne_bytes(read(input)), 360000);
    let mut mesh: Vec<Triangle> = (0..120000)
        .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| f32::from_ne_bytes(read(input)))))
        .collect();
    for context in 0..2 {
        for layout in [2, 4, 8] {
            let mut moved = mesh.clone();
            for v in moved.iter_mut().flatten() {
                v[2] += 2.;
            }
            let label = format!("{kernel:?} context {context} BVH{layout}");
            macro_rules! run {
                ($tree:ident,$query:expr) => {
                    trace!(input, &label, 300, $query);
                    $tree.refit(&moved);
                    trace!(input, &format!("{label} refit"), 300, $query);
                };
            }
            macro_rules! wide {
                ($lanes:literal) => {{
                    let mut tree = DynamicCpuBvh::<$lanes>::build(&mesh, settings);
                    tree.set_kernel(kernel);
                    run!(tree, tree.packed());
                }};
            }
            match layout {
                2 => {
                    let mut tree = Bvh::build_configured(&mesh, settings);
                    run!(tree, tree);
                }
                4 => wide!(4),
                8 => wide!(8),
                _ => unreachable!(),
            }
            mesh = moved;
            for v in mesh.iter_mut().flatten() {
                v[2] -= 2.;
            }
            let hq = BuildSettings {
                use_spatial_splits: true,
                ..settings
            };
            let label = format!("{label} HQ");
            macro_rules! high {
                ($lanes:literal) => {{
                    let mut tree = CpuBvh::<$lanes>::build_configured(&mesh, hq);
                    tree.set_kernel(kernel);
                    trace!(input, &label, 300, tree);
                }};
            }
            match layout {
                2 => trace!(input, &label, 300, Bvh::build_configured(&mesh, hq)),
                4 => high!(4),
                8 => high!(8),
                _ => unreachable!(),
            }
        }
    }
}

fn cache<'a>(input: &mut &'a [u8]) -> &'a [u8] {
    let len = u32::from_ne_bytes(read(input)) as usize;
    let (bytes, rest) = input.split_at(len);
    *input = rest;
    bytes
}

fn caches(input: &mut &[u8], kernel: CpuKernel, mesh: &[Triangle], settings: BuildSettings) {
    use tinybvh_rust::CwBvh;
    let bytes = cache(input);
    assert!(Bvh::load_with_mesh(bytes, &mesh[..100]).is_err());
    let binary = Bvh::load_with_mesh(bytes, mesh).unwrap();
    trace!(input, "loaded BVH", 3000, binary);
    macro_rules! cpu {
        ($name:literal, $tree:expr) => {{
            let mut tree = $tree;
            tree.set_kernel(kernel);
            trace!(input, $name, 3000, tree);
        }};
    }
    cpu!("loaded CPU4", CpuBvh::<4>::load(cache(input)).unwrap());
    cpu!("loaded CPU8", CpuBvh::<8>::load(cache(input)).unwrap());
    let cw = CwBvh::load(cache(input)).unwrap();
    trace!(input, "loaded CWBVH", 3000, cw);
    let mut original = CpuBvh::<8>::build_configured(mesh, settings);
    original.set_kernel(kernel);
    assert!(CpuBvh::<8>::load(&[]).is_err());
    trace!(input, "CPU8 after failed load", 3000, original);

    // Each C handle converts from a fresh copy of the same binary cache.
    let source = cache(input);
    trace!(input, "converted GPU", 3000, GpuBvh::load(source).unwrap());
    cpu!("converted CPU4", CpuBvh::<4>::load(source).unwrap());
    cpu!("converted CPU8", CpuBvh::<8>::load(source).unwrap());
    trace!(
        input,
        "converted GPU4",
        3000,
        Gpu4Bvh::load(source).unwrap()
    );
    let cw = CwFormat {
        avx2_order: kernel == CpuKernel::Avx2,
        precomputed: false,
    }
    .load(source)
    .unwrap();
    trace!(input, "converted CWBVH", 3000, cw);
    let embedded = Bvh::load(cache(input)).unwrap();
    trace!(input, "embedded geometry", 3000, embedded);
}
