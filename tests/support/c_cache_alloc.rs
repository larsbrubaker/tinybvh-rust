use std::{fmt::Write, sync::Mutex};
use tinybvh_rust::c_api::*;

pub struct Pool {
    deny: usize,
    width: std::sync::OnceLock<usize>,
    log: Mutex<(Vec<Option<usize>>, String)>,
}
impl Pool {
    pub fn new(trial: usize) -> Self {
        Self {
            width: Default::default(),
            deny: if trial == 0 { 0 } else { trial + 1 },
            log: Mutex::default(),
        }
    }
    pub fn job(&self, event: &str) {
        self.log.lock().unwrap().1.push_str(event);
    }
    pub fn schedule(&self, n: u32) {
        write!(self.log.lock().unwrap().1, " P{n}").unwrap();
    }
    pub fn trace(&self, input: &mut &[u8]) {
        let end = input.iter().position(|&x| x == b'\n').unwrap();
        let trace = std::mem::take(&mut self.log.lock().unwrap().1);
        assert_eq!(trace, std::str::from_utf8(&input[..end]).unwrap());
        *input = &input[end + 1..];
    }
    pub fn owns<T>(&self, values: &[T]) {
        let owned = self
            .log
            .lock()
            .unwrap()
            .0
            .contains(&Some(values.as_ptr() as usize));
        assert!(owned);
    }
    pub fn check(&self) {
        assert!(self.log.lock().unwrap().0.iter().all(Option::is_none));
    }
}
// Extra capacity belongs to the allocator. It must not enter the saved
// allocatedBlocks field or change the reported buffer length.
fn capacity(part: HandlePart) -> usize {
    part.count()
        + match part {
            HandlePart::CpuLines(_)
            | HandlePart::GpuBlocks(_)
            | HandlePart::DobbNodes(_)
            | HandlePart::DobbIndices(_)
            | HandlePart::GpuTriangleBlocks(_) => 7,
            _ => 0,
        }
}
impl HandleAllocator for Pool {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let mut log = self.log.lock().unwrap();
        let i = log.0.len();
        if i >= 2 {
            // MBVHNode ends with dummy words to round each C++ record
            // up to 16 bytes. Safe Rust stores only the live fields.
            let stride = match part {
                HandlePart::Nodes(_) => {
                    self.width.get_or_init(|| size_of::<T>() / 8);
                    size_of::<T>()
                }
                // The C++ optimizer uses an Index per arrival. Rust
                // only needs to record whether the first child arrived.
                HandlePart::OptimizeArrivals(_)
                | HandlePart::OptimizeWinners(_)
                | HandlePart::OptimizeLeaves(_)
                | HandlePart::OptimizeCounts(_) => *self.width.get().unwrap(),
                HandlePart::SweepBounds(_) | HandlePart::SweepTemporary(_) => {
                    6 * self.width.get().unwrap()
                }
                HandlePart::SpatialBounds(_) | HandlePart::HplocTree(_) => {
                    8 * self.width.get().unwrap()
                }
                HandlePart::SpatialEnter(_)
                | HandlePart::SpatialExit(_)
                | HandlePart::SpatialTemporary(_)
                | HandlePart::FragmentCounter
                | HandlePart::NodeCounter
                | HandlePart::HplocClusters(_) => *self.width.get().unwrap(),
                HandlePart::BonsaiParts(_) => 320,
                HandlePart::BonsaiTask => 448,
                HandlePart::BonsaiMasks(_) => 1,
                HandlePart::BonsaiPromoted(_) => 32,
                HandlePart::BonsaiCells(_) => 8,
                HandlePart::BonsaiHistogram(_)
                | HandlePart::BonsaiOrder(_)
                | HandlePart::BonsaiVacated(_)
                | HandlePart::BonsaiOffsets(_)
                | HandlePart::PresplitCounts(_) => 4,
                HandlePart::CompactJobs(_) => 5 * self.width.get().unwrap(),
                HandlePart::WideNodes(_) => size_of::<T>().next_multiple_of(16),
                _ => size_of::<T>(),
            };
            write!(log.1, " A{}", part.count() * stride).unwrap();
            if i == self.deny {
                return None;
            }
        }
        let v = Vec::with_capacity(capacity(part));
        log.0.push(Some(v.as_ptr() as usize));
        Some(v)
    }
    fn release<T>(&self, part: HandlePart, v: Vec<T>) {
        assert!(v.is_empty());
        assert_eq!(v.capacity(), capacity(part));
        let mut log = self.log.lock().unwrap();
        let i = log
            .0
            .iter()
            .position(|&p| p == Some(v.as_ptr() as usize))
            .unwrap();
        log.0[i] = None;
        if self.deny == 0 {
            write!(log.1, " F{i}").unwrap();
        }
    }
}
pub fn status(input: &mut &[u8], result: Result<(), Code>) {
    assert_eq!(
        result.err().unwrap_or(Code::Success) as i32,
        i32::from_ne_bytes(super::take(input))
    );
    if result.is_err() {
        let end = input.iter().position(|&x| x == 0).unwrap();
        assert_eq!(last_error_bytes(), &input[..end]);
        *input = &input[end + 1..];
    }
}
macro_rules! requests {
    ($input:ident,$image:ident,$path:ident,$handle:ident,$view:ident,$layout:ident,$geometry:ident,$data:ident,$indexed:ident,$faces:ident,$disk:ident) => {{
        use std::sync::Arc;
        use tinybvh_rust::BvhContext;
        std::fs::write($path, $image).unwrap();
        for external in [false, true] {
            let count = if external {
                2
            } else {
                3 + usize::from($indexed)
            };
            let g = external.then_some($geometry {
                vertices: Some(&$data.0),
                vertex_count: 6,
                prim_count: 2,
                indices: $indexed.then_some(&$faces),
                ..Default::default()
            });
            for trial in 0..=count {
                let pool = Arc::new(cache_alloc::Pool::new(trial));
                let mut h = $handle::new_with_allocator(
                    Layout::$layout as i32,
                    &BvhContext::serial(),
                    pool.clone(),
                )
                .unwrap();
                for _ in 0..if trial == 0 { 2 } else { 1 } {
                    let result = if $disk {
                        h.load($path, g)
                    } else {
                        h.load_bytes($path, $image, g)
                    };
                    pool.trace($input);
                    cache_alloc::status($input, result);
                    cache_alloc::status($input, h.info().map(|_| ()));
                    if trial == 0 {
                        let $view::Nodes(nodes) = h.buffer(Buffer::Nodes).unwrap() else {
                            panic!()
                        };
                        let $view::PrimIndices(ids) = h.buffer(Buffer::PrimIndices).unwrap() else {
                            panic!()
                        };
                        pool.owns(nodes);
                        pool.owns(ids);
                        assert_eq!(ids.len(), 2);
                    }
                }
                drop(h);
                pool.trace($input);
                pool.check();
            }
        }
    }};
}
pub(super) use requests;

// File capacities are metadata, never an unchecked allocation budget.
#[test]
fn spare_slots_cannot_force_an_unbounded_allocation() {
    use std::sync::Arc;
    use tinybvh_rust::BvhContext;
    let mesh = [
        [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        [[2., 0., 0.], [3., 0., 0.], [2., 1., 0.]],
    ];
    let mut original = SingleHandle::new(Layout::Bvh as i32).unwrap();
    original.build(&mesh, Quality::Quick).unwrap();
    let mut image = original.save_bytes().unwrap();
    // Header and primitive count precede the 400-byte f32 object.
    let allocated = 8 + 124;
    image[allocated..allocated + 4].copy_from_slice(&u32::MAX.to_ne_bytes());
    let pool = Arc::new(Pool::new(0));
    let mut h =
        SingleHandle::new_with_allocator(Layout::Bvh as i32, &BvhContext::serial(), pool.clone())
            .unwrap();
    h.load_bytes("inflated", &image, None).unwrap();
    pool.trace(&mut &b" A192 A8 A96\n"[..]);
    let mut expected = image.clone();
    expected[8 + 216] = 1; // ownsGeometry after loading embedded vertices
    assert_eq!(h.save_bytes().unwrap(), expected);
    h.optimize(1).unwrap();
    h.build(&mesh, Quality::Quick).unwrap();
    assert_eq!(h.save_bytes().unwrap(), original.save_bytes().unwrap());
    drop(h);
    pool.check();
}
