use super::{
    cache_alloc::{status, Pool},
    take,
};
use std::sync::Arc;
use tinybvh_rust::{c_api::*, BvhContext, Ray};

fn view(input: &mut &[u8], pool: &Pool, h: &SingleHandle<'_>, leaf: bool, distance: f32) {
    for which in [Buffer::Nodes, Buffer::Triangles, Buffer::PrimIndices] {
        let result = h.buffer(which);
        status(input, result.map(|_| ()));
        let Ok(data) = result else { continue };
        let bytes: Vec<_> = match data {
            SingleBuffer::GpuNodes(nodes) => {
                pool.owns(nodes);
                nodes.iter().flat_map(|n| n.to_ne_bytes()).collect()
            }
            SingleBuffer::Vertices(v) => {
                pool.owns(v);
                v.iter().flatten().flat_map(|x| x.to_ne_bytes()).collect()
            }
            SingleBuffer::PrimIndices(ids) => {
                pool.owns(ids);
                ids.iter().flat_map(|id| id.to_ne_bytes()).collect()
            }
            _ => panic!(),
        };
        let n = u32::from_ne_bytes(take(input)) as usize;
        assert_eq!(bytes.len(), n);
        assert_eq!(bytes, &input[..n]);
        *input = &input[n..];
    }
    let mut ray = Ray::new([0.25, 0.25, -1.], [0., 0., 1.], 10.);
    let cost = h.intersect(&mut ray).unwrap();
    assert_eq!(ray.hit.t, distance);
    if !leaf {
        assert_eq!(cost, i32::from_ne_bytes(take(input)));
        for x in [ray.hit.t, ray.hit.u, ray.hit.v] {
            assert_eq!(x.to_ne_bytes(), take(input));
        }
        assert_eq!(ray.hit.prim.to_ne_bytes(), take(input));
    }
}

pub fn compare(input: &mut &[u8], path: &str, disk: bool) {
    #[repr(align(16))]
    struct Aligned([u8; 192]);
    let mut data = Aligned([0; 192]);
    for (i, v) in data.0.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let values = [
            (2 * (i / 3) + usize::from(i % 3 == 1)) as f32,
            f32::from(i % 3 == 2),
            3.,
            0.125 * i as f32,
        ];
        for (b, x) in v.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            b.copy_from_slice(&x.to_ne_bytes())
        }
    }
    for (leaf, count) in [(true, 4), (false, 5), (false, 6)] {
        let n = u32::from_ne_bytes(take(input)) as usize;
        let (image, rest) = input.split_at(n);
        *input = rest;
        if disk {
            std::fs::write(path, image).unwrap();
        }
        for fail in 0..=count {
            let pool = Arc::new(Pool::new(fail));
            let mut h = SingleHandle::new_with_allocator(
                Layout::Gpu as i32,
                &BvhContext::serial(),
                pool.clone(),
            )
            .unwrap();
            let r = if disk {
                h.load(path, None)
            } else {
                h.load_bytes(path, image, None)
            };
            pool.trace(input);
            status(input, r);
            status(input, h.info().map(|_| ()));
            if fail == 0 {
                view(input, &pool, &h, leaf, 1.);
                let wrong = SingleGeometry {
                    prim_count: if leaf { 2 } else { 33 },
                    ..Default::default()
                };
                for supplied in [Some(wrong), None] {
                    let r = if disk {
                        h.load(path, supplied)
                    } else {
                        h.load_bytes(path, image, supplied)
                    };
                    pool.trace(input);
                    status(input, r);
                    view(input, &pool, &h, leaf, 1.);
                }
                h.set_settings(Settings {
                    flags: 0,
                    c_trav: 2.5,
                    c_int: 3.25,
                    ..Default::default()
                })
                .unwrap();
                for m in [1, 4] {
                    h.build_strided(
                        SingleGeometry {
                            vertices: Some(&data.0),
                            vertex_count: m * 3,
                            prim_count: m,
                            ..Default::default()
                        },
                        Quality::Default,
                    )
                    .unwrap();
                    pool.trace(input);
                    view(input, &pool, &h, m == 1, 4.);
                }
            }
            drop(h);
            pool.trace(input);
            pool.check();
        }
    }
}
