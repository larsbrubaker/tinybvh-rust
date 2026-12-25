use super::{state, status, take, Pool};
use std::sync::Arc;
use tinybvh_rust::{c_api::*, BvhContext, Ray};

pub(super) fn compare(input: &mut &[u8]) {
    let mesh: Vec<_> = (0..131)
        .map(|i| {
            let x = (2 * (i % 17)) as f32;
            let y = (2 * (i / 17)) as f32;
            [[x, y, 0.], [x + 1., y, 0.], [x, y + 1., 0.]]
        })
        .collect();
    let faces: Vec<_> = (0..131)
        .rev()
        .map(|j| [3 * j, 3 * j + 1, 3 * j + 2])
        .collect();
    for mode in 0..5 {
        let (mut fail, mut count) = (0, 0);
        while fail <= count {
            let pool = Arc::new(Pool::new(fail));
            let mut tree = SingleHandle::new_with_allocator(
                Layout::Dobb as i32,
                &BvhContext::serial(),
                pool.clone(),
            )
            .unwrap();
            let flags = match mode {
                0 => BUILD_BINNED,
                1 => BUILD_BINNED | BUILD_FULL_SWEEP,
                2 => BUILD_BINNED | BUILD_HPLOC,
                3 => BUILD_BINNED | BUILD_USE_SIMD,
                _ => BUILD_USE_SIMD | BUILD_MINIMIZE_MEM_USE,
            };
            let mut s = Settings {
                flags,
                bonsai_grid_prims: 16,
                c_int: 1.25,
                c_trav: 3.5,
                ..Default::default()
            };
            tree.set_settings(s).unwrap();
            for (step, n) in [7, 7, 131, 19].into_iter().enumerate() {
                let label = format!("DOBB mode {mode} step {step} refusal {fail}");
                let r = if step == 2 {
                    tree.build_indexed(mesh.as_flattened(), &faces, Quality::Default)
                } else {
                    tree.build(&mesh[..n], Quality::Default)
                };
                pool.trace(input);
                status(input, r);
                status(input, tree.info().map(|_| ()));
                if r.is_err() {
                    assert_ne!(fail, 0);
                    break;
                }
                if fail == 0 {
                    state(input, &tree, &pool, &label);
                }
                for edit in [false, true] {
                    if edit {
                        s.c_trav = if step % 2 == 1 { 3.5 } else { 0.75 };
                        tree.set_settings(s).unwrap();
                    }
                    if fail != 0 {
                        continue;
                    }
                    let mut ray = Ray::new([0.25, 0.25, -1.], [0., 0., 1.], 10.);
                    let cost = tree.intersect(&mut ray).unwrap();
                    assert_eq!(cost.to_ne_bytes(), take(input), "{label}");
                    for x in [ray.hit.t, ray.hit.u, ray.hit.v] {
                        assert_eq!(x.to_ne_bytes(), take(input), "{label}");
                    }
                    assert_eq!(ray.hit.prim.to_ne_bytes(), take(input), "{label}");
                }
            }
            if fail == 0 {
                count = take::<1>(input)[0] as usize;
            }
            drop(tree);
            pool.trace(input);
            pool.check();
            fail += 1;
        }
    }
}
