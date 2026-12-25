use tinybvh_rust::c_api::Layout;

// A reused f32 CPU leaf can contain bytes from a former interior node
// after its 40 live words. Follow the actual links to skip only this padding.
pub fn compare_payload(layout: i32, cpp: &[u8], rust: &[u8], label: &str) {
    let mut padding = vec![false; cpp.len()];
    if layout == Layout::Cpu4 as i32 || layout == Layout::Cpu8 as i32 {
        let lanes = if layout == Layout::Cpu4 as i32 { 4 } else { 8 };
        let mut stack = vec![0];
        while let Some(node) = stack.pop() {
            let start = node + 24 * lanes;
            for word in cpp[start..start + 4 * lanes].chunks_exact(4) {
                let child = u32::from_ne_bytes(word.try_into().unwrap());
                if child >> 31 != 0 {
                    continue;
                }
                let offset = (child as usize & 0x1fff_ffff) * 64;
                assert!(offset > node);
                if child >> 30 != 0 {
                    padding[offset + 160..offset + 192].fill(true);
                } else {
                    stack.push(offset);
                }
            }
        }
    }
    assert_eq!(cpp.len(), rust.len(), "{label}");
    if let Some(i) = (0..cpp.len()).find(|&i| !padding[i] && cpp[i] != rust[i]) {
        panic!(
            "{label} payload byte {i} Rust {} vs C++ {}",
            rust[i], cpp[i]
        );
    }
}
