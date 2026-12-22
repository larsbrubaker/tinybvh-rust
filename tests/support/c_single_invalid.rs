#[path = "c_single_discard.rs"]
mod discard;
use super::{message, read, CpuKernel};
use tinybvh_rust::c_api::*;

#[repr(align(16))]
struct Vertices([u8; 128]);

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let data = Vertices([0; 128]);
    let mut indices = [[[0, 1, 2], [2, 3, 0]]; 6];
    for i in (0..6).rev() {
        if i < 5 {
            indices[i] = indices[i + 1];
        }
        indices[i].as_flattened_mut()[i] = if i % 2 == 1 { u32::MAX } else { 4 };
    }
    let mut h = SingleHandle::new(Layout::Cpu4 as i32).unwrap();
    h.set_kernel(kernel);
    let mut reject = |g| {
        let code = h.build_strided(g, Quality::Quick).unwrap_err();
        assert_eq!(code, Code::InvalidArgument);
        assert_eq!(i32::from_ne_bytes(read(input)), code as i32);
        message(input, &last_error());
    };
    let mut g = SingleGeometry {
        vertex_count: 4,
        vertex_stride: 8,
        ..Default::default()
    };
    reject(g);
    g.vertices = Some(&data.0[8..]);
    reject(g);
    g.vertices = Some(&data.0);
    reject(g);
    g.vertex_stride = 24;
    reject(g);
    g.vertex_stride = 0;
    g.vertex_count = 2;
    reject(g);
    g.vertex_count = 4;
    g.prim_count = u32::MAX as usize;
    reject(g);
    g.indices = Some(&indices[5]);
    g.prim_count = 0;
    reject(g);
    g.prim_count = 2;
    g.vertex_count = 0;
    reject(g);
    g.vertex_count = 4;
    for bad in indices.iter().rev() {
        g.indices = Some(bad);
        reject(g);
    }

    discard::check(input, kernel);

    // The C API has no length metadata. Check the extra safe slice guards.
    g.indices = Some(&indices[5][..1]);
    assert_eq!(
        h.build_strided(g, Quality::Default),
        Err(Code::InvalidArgument)
    );
    assert_eq!(last_error(), "tbvh_build: index buffer too short");
    g.indices = None;
    g.prim_count = 1;
    g.vertices = Some(&data.0[..43]);
    assert_eq!(
        h.build_strided(g, Quality::Default),
        Err(Code::InvalidArgument)
    );
    assert_eq!(last_error(), "tbvh_build: vertex buffer too short");
    #[cfg(target_pointer_width = "64")]
    {
        g.vertex_count = u32::MAX as usize + 1;
        assert_eq!(
            h.build_strided(g, Quality::Default),
            Err(Code::InvalidArgument)
        );
        assert_eq!(last_error(), "tbvh_build: geometry field exceeds u32");
    }
}
