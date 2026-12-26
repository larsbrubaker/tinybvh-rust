//! AuditGeometry and BuildBaseline from the offline optimizer.
use super::calibration::Target;
use tinybvh_rust::{
    math::{cross, length, sub},
    BuildSettings, BvhSlot, Triangle, Vec3,
};
#[path = "face.rs"]
mod face;

#[derive(Default)]
pub struct Audit {
    pub non_finite: u32,
    pub degenerate: u32,
    pub redundant: u32,
    pub worst_copies: u32,
    pub worst_at: Vec3,
    pub keep: Vec<u32>,
    pub faces: Vec<[u32; 3]>,
}

impl Audit {
    pub fn dropped(&self) -> u32 {
        self.non_finite + self.degenerate + self.redundant
    }
    pub fn report(&self, n: usize) {
        if self.dropped() == 0 {
            println!("No duplicate, degenerate or non-finite triangles.");
            return;
        }
        println!(
            "{} non-finite, {} zero-area, {} redundant copies out of {n} triangles ({:.2}%)",
            self.non_finite,
            self.degenerate,
            self.redundant,
            100. * self.dropped() as f64 / n as f64
        );
        if self.worst_copies > 1 {
            println!(
                "Most repeated triangle occurs {} times near {:?}",
                self.worst_copies, self.worst_at
            );
        }
        if !self.keep.is_empty() {
            println!("Retained {} original triangle IDs.", self.keep.len())
        }
    }
}

// Compare positions numerically to choose a rotation, then compare raw
// words for equality. Reflections and changes in zero sign stay distinct.
pub fn canonical(tri: Triangle) -> [u32; 9] {
    let mut first = 0;
    for i in 1..3 {
        if tri[i] < tri[first] {
            first = i;
        }
    }
    std::array::from_fn(|i| tri[(first + i / 3) % 3][i % 3].to_bits())
}
pub fn hash(words: &[u32; 9]) -> u64 {
    words.iter().fold(0xcbf29ce484222325, |h, &x| {
        (h ^ u64::from(x)).wrapping_mul(0x100000001b3)
    })
}

pub fn audit(mesh: &[Triangle], fix: bool) -> Audit {
    assert!(mesh.len() <= u32::MAX as usize / 3);
    let mut out = Audit::default();
    let mut drop = vec![false; mesh.len()];
    let mut keys = Vec::with_capacity(mesh.len());
    for (id, &tri) in mesh.iter().enumerate() {
        let [a, b, c] = tri;
        if tri.iter().flatten().any(|v| !(-3e38..=3e38).contains(v)) {
            out.non_finite += 1;
            drop[id] = true;
        } else if length(cross(sub(b, a), sub(c, a))) == 0. {
            out.degenerate += 1;
            drop[id] = true;
        } else {
            keys.push((hash(&canonical(tri)), id));
        }
    }
    keys.sort_unstable();
    for group in keys.chunk_by(|a, b| a.0 == b.0) {
        for (i, &(_, id)) in group.iter().enumerate() {
            if drop[id] {
                continue;
            }
            let words = canonical(mesh[id]);
            let mut copies = 1;
            for &(_, other) in &group[i + 1..] {
                if !drop[other] && canonical(mesh[other]) == words {
                    copies += 1;
                    out.redundant += 1;
                    drop[other] = true;
                }
            }
            if copies > out.worst_copies {
                let [a, b, c] = mesh[id];
                out.worst_copies = copies;
                out.worst_at = std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.);
            }
        }
    }
    if fix && out.dropped() > 0 {
        for (id, skip) in drop.into_iter().enumerate() {
            if !skip {
                out.keep.push(id as u32);
                out.faces
                    .push(face::original_face(id as u32, mesh.len() as u32));
            }
        }
    }
    out
}

pub fn budget(target: Target) -> u32 {
    match target {
        Target::Binary | Target::BinaryGpu => 0,
        Target::Cpu4 | Target::Cpu8 | Target::Gpu4 => 4,
        Target::Compressed => 3,
        Target::Amd4 => 1,
        Target::Amd8 => 2,
    }
}

pub fn baseline(mesh: &[Triangle], filter: &Audit, target: Target, no_splits: bool) -> [f32; 2] {
    let limit = budget(target);
    let cfg = BuildSettings {
        simd: None,
        use_spatial_splits: !no_splits,
        hq_leaf_prims: limit,
        ..Default::default()
    };
    let mut slot = BvhSlot::default();
    slot.set_leaf_quads(limit == 4);
    if filter.faces.is_empty() {
        slot.rebuild(mesh, cfg)
    } else {
        slot.rebuild_indexed(mesh.as_flattened(), &filter.faces, cfg);
    }
    let mut tree = slot.into_tree().unwrap();
    if limit != 0 {
        tree.split_leaves(limit)
    }
    [tree.sah_cost(), tree.epo_cost()]
}
