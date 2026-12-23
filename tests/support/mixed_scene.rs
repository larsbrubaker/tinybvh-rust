// Fixture for kernels/traverse_tlas.cl with BLASDesc from raytracer.cl.
use tinybvh_rust::{BuildSettings, Bvh, CwBvh, GpuBvh, Instance, Triangle};

use super::host;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Edges,
    Precomputed,
    Host,
}

impl Layout {
    pub const ALL: [Self; 3] = [Self::Edges, Self::Precomputed, Self::Host];
}

const N: usize = 20;
const LAYOUTS: [u32; 4] = [2, 3, 4, 4];
const BLAS: [usize; 12] = [2, 0, 3, 1, 1, 3, 0, 2, 3, 1, 2, 0];
const NONE: u32 = 0x99999999;

fn triangle(blas: usize, prim: usize) -> Triangle {
    let tile = (prim * 7 + blas * 3) % N;
    let x = 2. * (tile % 5) as f32;
    let y = 2. * (tile / 5) as f32;
    let z = 0.25 * ((prim + 2 * blas) % 4) as f32;
    [[x, y, z], [x + 1., y, z], [x, y + 1., z]]
}

// Four overlapping pairs, four separate placements. The second layer shares
// the same projected grid but has different primitive numbers and depths.
fn translation(i: usize) -> [f32; 3] {
    [
        12. * (i % 4) as f32,
        10. * ((i / 4) % 2) as f32,
        2. * (i / 8) as f32,
    ]
}

fn words(data: impl IntoIterator<Item = u32>) -> Vec<u8> {
    data.into_iter().flat_map(u32::to_le_bytes).collect()
}

// Permute axes, reflect, shear and scale. Apply the same linear map
// to the instance translations and rays so all overlapping pairs survive.
fn world([x, y, z]: [f32; 3]) -> [f32; 3] {
    [2. * y, -z, 0.5 * x + 0.25 * y]
}

fn encode(mut ray: [f32; 12], affine: bool) -> Vec<u8> {
    if affine {
        let o = world([ray[0], ray[1], ray[2]]);
        let d = world([ray[4], ray[5], ray[6]]);
        ray[..3].copy_from_slice(&o);
        ray[4..7].copy_from_slice(&d);
        ray[8..11].copy_from_slice(&d.map(|v| 1. / v));
    }
    words(ray.map(f32::to_bits))
}

fn probes(affine: bool) -> Vec<u8> {
    let mut rays = vec![];
    for (i, &b) in BLAS.iter().enumerate() {
        let [tx, ty, tz] = translation(i);
        for prim in 0..N {
            let [x, y, z] = triangle(b, prim)[0];
            for sample in 0..8 {
                let dx = if sample & 1 == 0 { 1. / 32. } else { -1. / 32. };
                let dy = if sample & 2 == 0 { 1. / 64. } else { -1. / 64. };
                let dz = if sample & 4 == 0 { 1. } else { -1. };
                let (u, v) = match sample % 4 {
                    0 => (0.2109375, 0.2421875),
                    1 => (0.5078125, 0.1484375),
                    2 => (0.3359375, 0.3671875),
                    _ => (0.8359375, 0.8046875), // inside box, outside triangle
                };
                let far = if sample == 6 { 3. } else { 9. };
                let shadow = [3., 5., 4., 9., 7., 3., 9., 2.][sample];
                let ray = [
                    tx + x + u - 4. * dx,
                    ty + y + v - 4. * dy,
                    tz + z - 4. * dz,
                    far,
                    dx,
                    dy,
                    dz,
                    shadow,
                    1. / dx,
                    1. / dy,
                    1. / dz,
                    0.,
                ];
                rays.extend(encode(ray, affine));
            }
        }
    }
    // The binary kernel includes the hypotenuse. The precomputed
    // compressed kernel uses a strict upper bound. Use solo placements
    // without opacity maps so no second surface can hide the difference.
    for i in [5, 6, 7] {
        let [tx, ty, tz] = translation(i);
        for prim in 0..N {
            let [x, y, z] = triangle(BLAS[i], prim)[0];
            let ray = [
                tx + x + 0.125,
                ty + y + 0.6875,
                tz + z - 4.,
                9.,
                1. / 32.,
                1. / 64.,
                1.,
                5.,
                32.,
                64.,
                1.,
                0.,
            ];
            rays.extend(encode(ray, affine));
        }
    }
    rays
}

/// In the order used by mixed_opencl.cpp. Node, triangle and instance
/// records use the pinned little-endian GPU layout.
pub fn scene(layout: Layout, affine: bool) -> [Vec<u8>; 11] {
    assert_eq!(u32::to_ne_bytes(1), [1, 0, 0, 0]);

    let meshes: Vec<Vec<Triangle>> = (0..LAYOUTS.len())
        .map(|b| (0..N).map(|i| triangle(b, i)).collect())
        .collect();
    let trees: Vec<_> = meshes
        .iter()
        .map(|m| Bvh::build_with_threads(m, 1))
        .collect();
    let precomputed = layout != Layout::Edges;
    // The pinned host can upload only one static mesh without aliasing.
    let kinds = if layout == Layout::Host {
        [2, 3, 4, 2]
    } else {
        LAYOUTS
    };
    let mut desc = vec![];
    let mut nodes = vec![];
    let mut indices = vec![];
    let mut tris = vec![];
    let mut cw_nodes = vec![];
    let mut cw_tris = vec![];
    let mut static_blas = vec![];
    let mut binary = Vec::new();
    // Prefix guarantees that reading from offset zero cannot accidentally
    // reproduce the coverage of the second binary BLAS.
    let mut maps = vec![0; 32];
    for (b, &kind) in kinds.iter().enumerate() {
        let mut d = [0, 0, 0, (b * N) as u32, NONE, 0, 0, kind];
        if kind == 4 {
            let mut source = Bvh::build_with_threads(&meshes[b], 1);
            let cw = if precomputed {
                CwBvh::from_bvh_precomputed(&mut source, 1)
            } else {
                CwBvh::from_bvh(&mut source, 1)
            };
            assert_eq!(cw.triangle_stride(), if precomputed { 4 } else { 3 });
            // traverse_tlas.cl always addresses groups of four float4s,
            // even for three-row edge triangles. Twenty triangles align.
            assert_eq!(cw_tris.len() % 64, 0);
            d[5] = (cw_nodes.len() / 80) as u32;
            d[6] = (cw_tris.len() / 64) as u32;
            cw_nodes.extend(words(cw.node_blocks().iter().flatten().copied()));
            cw_tris.extend(words(cw.triangle_blocks().iter().flatten().copied()));
            static_blas.push(cw);
        } else {
            let gpu = GpuBvh::from_bvh(&trees[b]);
            d[0] = (nodes.len() / 64) as u32;
            d[1] = (indices.len() / 4) as u32;
            d[2] = (tris.len() / 48) as u32;
            if kind == 3 {
                d[4] = maps.len() as u32;
                for id in 0..N {
                    maps.extend([if id % 2 == 0 { 0xaaaaaaaa } else { 0x55555555 }; 32]);
                }
            }
            let data = (
                gpu.node_bytes(),
                words(trees[b].primitive_indices().iter().copied()),
                gpu.vertex_bytes(),
            );
            if layout == Layout::Host {
                binary.push(data);
            } else {
                nodes.extend(data.0);
                indices.extend(data.1);
                tris.extend(data.2);
            }
        }
        desc.extend(words(d));
    }
    let instances: Vec<_> = BLAS
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            let [x, y, z] = translation(i);
            let t = if affine {
                let [a, b, c] = world([x, y, z]);
                [
                    0., 2., 0., a, 0., 0., -1., b, 0.5, 0.25, 0., c, 0., 0., 0., 1.,
                ]
            } else {
                [1., 0., 0., x, 0., 1., 0., y, 0., 0., 1., z, 0., 0., 0., 1.]
            };
            if kinds[b] != 4 {
                Instance::new(&trees[b], t)
            } else {
                Instance::from_cwbvh(&static_blas[b - 2], t)
            }
        })
        .collect();
    let top = GpuBvh::build_instances_configured(
        &instances,
        BuildSettings {
            threads: 1,
            simd: None,
            ..Default::default()
        },
    );
    let order = top.binary().primitive_indices();
    assert!(top.nodes().len() > 1 && order.iter().enumerate().any(|(i, &id)| i != id as usize));
    let top_nodes = top.nodes().iter().flat_map(|n| n.to_ne_bytes()).collect();
    let order = words(order.iter().copied());
    let records = instances
        .iter()
        .zip(BLAS)
        .flat_map(|(item, b)| item.to_ne_bytes(b as u32))
        .collect();
    let probes = probes(affine);
    if layout == Layout::Host {
        let maps = words(maps);
        let fat = [0u8; N * 192];
        let mut binary = binary.iter();
        let pool: Vec<_> = kinds
            .iter()
            .enumerate()
            .map(|(b, &kind)| {
                let mesh = if kind == 4 {
                    host::Mesh {
                        kind,
                        nodes: &cw_nodes,
                        indices: &[],
                        triangles: &cw_tris,
                        fat: &fat,
                        maps: &[],
                    }
                } else {
                    let (nodes, indices, triangles) = binary.next().unwrap();
                    host::Mesh {
                        kind,
                        nodes,
                        indices,
                        triangles,
                        fat: &fat,
                        maps: if b == 1 { &maps[128..] } else { &[] },
                    }
                };
                Some(mesh)
            })
            .collect();
        return host::traversal(&pool, [top_nodes, order, records, probes]).unwrap();
    }
    [
        top_nodes,
        order,
        records,
        desc,
        nodes,
        indices,
        tris,
        cw_nodes,
        cw_tris,
        words(maps),
        probes,
    ]
}
