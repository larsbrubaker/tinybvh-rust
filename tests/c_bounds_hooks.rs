use std::{
    cell::RefCell,
    process::Command,
    sync::atomic::{AtomicU32, Ordering::Relaxed},
};
use tinybvh_rust::{c_api::*, BvhContext, CustomGeometry, Hit, Ray, Vec3};

#[path = "support/c_bounds_refusal.rs"]
mod refusal;

const N: usize = 50_000;
thread_local! {
    static EVENTS: RefCell<Vec<u8>> = const {RefCell::new(Vec::new())};
}

struct Pool;
impl HandleAllocator for Pool {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let event = match part {
            HandlePart::Header | HandlePart::Layout(_) => None,
            HandlePart::BlasList(1) | HandlePart::NodeCounter => Some(3),
            HandlePart::Nodes(_) | HandlePart::Indices(_) | HandlePart::Fragments(_) => {
                let bytes = size_of::<T>() * part.count();
                assert_eq!(bytes % N, 0);
                Some(u8::try_from(bytes / N).unwrap())
            }
            _ => panic!("unexpected request {part:?}"),
        };
        EVENTS.with_borrow_mut(|v| v.extend(event));
        Some(Vec::with_capacity(part.count()))
    }
}

fn inline(job: Box<dyn FnOnce() + Send>) {
    EVENTS.with_borrow_mut(|v| v.push(1));
    job();
}

fn barrier() {
    EVENTS.with_borrow_mut(|v| v.push(2));
}

fn position(i: usize) -> Vec3 {
    [
        (i % 47) as f32 * 2.,
        (i % 23) as f32 * 2.,
        (i % 3) as f32 / 8.,
    ]
}

#[derive(Debug)]
struct Provider(AtomicU32);
impl CustomGeometry for Provider {
    fn primitive_count(&self) -> usize {
        N
    }
    fn bounds(&self, i: u32) -> (Vec3, Vec3) {
        assert_eq!(self.0.fetch_add(1, Relaxed), i);
        let [x, y, z] = position(i as usize);
        ([x + 32., y, z], [x + 33., y + 1., z])
    }
    fn intersect(&self, _: &Ray, _: u32) -> Option<Hit> {
        unreachable!()
    }
}

fn read<const W: usize>(input: &mut &[u8]) -> [u8; W] {
    let (a, b) = input.split_first_chunk().unwrap();
    *input = b;
    *a
}

macro_rules! snapshot {
    ($input:ident,$handle:ident,$result:expr,$buf:ident,$i:ty) => {{
        let status = $result.err().unwrap_or(Code::Success);
        let events = EVENTS.take();
        let end = $input.iter().position(|&e| e == 0).unwrap();
        assert_eq!(events, &$input[..end]);
        $input = &$input[end + 1..];
        assert_eq!(read::<1>(&mut $input), [status as u8]);
        if status == Code::Success {
            assert!(events.ends_with(&[1, 1, 1, 1, 1, 1, 1, 2]));
        } else {
            assert_eq!(status, Code::InvalidArgument);
            assert!(events.is_empty());
        }
        let $buf::Nodes(nodes) = $handle.buffer(Buffer::Nodes).unwrap() else {
            unreachable!()
        };
        assert_eq!(
            size_of_val(nodes) as u64,
            u64::from_ne_bytes(read(&mut $input))
        );
        for (i, node) in nodes.iter().enumerate() {
            if i == 1 {
                continue;
            }
            let words = node
                .min
                .into_iter()
                .map(|v| v.to_bits())
                .chain([node.left_first])
                .chain(node.max.into_iter().map(|v| v.to_bits()))
                .chain([node.tri_count]);
            for (field, word) in words.enumerate() {
                assert_eq!(
                    word,
                    <$i>::from_ne_bytes(read(&mut $input)),
                    "node {i} field {field}"
                );
            }
        }
        let $buf::PrimIndices(ids) = $handle.buffer(Buffer::PrimIndices).unwrap() else {
            unreachable!()
        };
        assert_eq!(ids.len(), N);
        assert_eq!(
            size_of_val(ids) as u64,
            u64::from_ne_bytes(read(&mut $input))
        );
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(id, <$i>::from_ne_bytes(read(&mut $input)), "slot {i}");
        }
    }};
}

macro_rules! tlas {
    ($input:ident,$top:ident,$blas:ident,$placement:ident,$buffer:ident,$i:ty) => {{
        let mut placements: Vec<_> = (0..N)
            .map(|i| {
                let mut p = $placement::new(0);
                for (k, x) in position(i).into_iter().enumerate() {
                    p.transform[4 * k + 3] = (x - 16.).into();
                }
                p
            })
            .collect();
        let result = $top.build_tlas(&mut placements, &[&$blas]);
        snapshot!($input, $top, result, $buffer, $i);
        let rejected = $top.build_tlas(&mut [], &[&$blas]);
        snapshot!($input, $top, rejected, $buffer, $i);
    }};
}

#[test]
fn handle_bounds_and_instances_obey_copied_hooks() {
    let output = oracle();
    let mut input = output.as_slice();
    macro_rules! layout {
        ($ty:ty,$id:expr) => {{
            use std::mem::{align_of, offset_of};
            for offset in [
                size_of::<$ty>(),
                align_of::<$ty>(),
                offset_of!($ty, transform),
                offset_of!($ty, inverse),
                offset_of!($ty, aabb_min),
                offset_of!($ty, blas_index),
                offset_of!($ty, aabb_max),
                offset_of!($ty, mask),
            ] {
                assert_eq!(offset as u32, u32::from_ne_bytes(read(&mut input)));
            }
            let initialized = offset_of!($ty, mask) + size_of::<u32>();
            let (record, rest) = input.split_at(initialized);
            assert_eq!(record, &<$ty>::new($id).to_ne_bytes()[..initialized]);
            input = rest;
        }};
    }
    layout!(SingleInstance, u32::MAX);
    layout!(DoubleInstance, u64::MAX);
    let settings = Settings {
        flags: BUILD_THREADED | BUILD_FULL_SWEEP,
        ..Default::default()
    };
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mesh_d = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mut blas = SingleHandle::new(Layout::Bvh as i32).unwrap();
    let mut blas_d = DoubleHandle::new(Layout::Double as i32).unwrap();
    blas.build(&mesh, Quality::Quick).unwrap();
    blas_d.build(&mesh_d, Quality::Quick).unwrap();
    // Both handles retain the copied hooks after the local context is gone.
    let (mut top, mut top_d) = {
        let ctx = BvhContext {
            spawn: Some(&inline),
            barrier: Some(&barrier),
            parallel_for: None,
        };
        (
            SingleHandle::new_with_allocator(Layout::Bvh as i32, &ctx, std::sync::Arc::new(Pool))
                .unwrap(),
            DoubleHandle::new_with_allocator(
                Layout::Double as i32,
                &ctx,
                std::sync::Arc::new(Pool),
            )
            .unwrap(),
        )
    };
    top.set_settings(settings).unwrap();
    top_d.set_settings(settings).unwrap();
    let provider = Provider(AtomicU32::new(0));
    snapshot!(input, top, top.build_custom(&provider), SingleBuffer, u32);
    assert_eq!(provider.0.load(Relaxed), N as u32);
    snapshot!(input, top, top.build_aabbs(&[]), SingleBuffer, u32);
    let boxes: Vec<_> = (0..N)
        .map(|i| {
            let [x, y, z] = position(i);
            [[x, y, z], [x + 1., y + 1., z]]
        })
        .collect();
    snapshot!(input, top, top.build_aabbs(&boxes), SingleBuffer, u32);
    tlas!(input, top, blas, SingleInstance, SingleBuffer, u32);
    refusal::single(&mut input, &blas, settings);
    tlas!(input, top_d, blas_d, DoubleInstance, DoubleBuffer, u64);
    refusal::double(&mut input, &blas_d, settings);
    assert!(input.is_empty());
}

fn oracle() -> Vec<u8> {
    let name = format!("target/c-bounds-hooks-{}", std::process::id());
    let object = format!("{name}.o");
    assert!(
        Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args([
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "-c",
                "tests/c_bounds_hooks.c",
                "-o",
                &object
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-DTINYBVH_NO_SIMD",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "cpp-reference/tiny_bvh_c.cpp",
                &object,
                "-o",
                &name
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&name).output().unwrap();
    std::fs::remove_file(object).unwrap();
    std::fs::remove_file(name).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}
