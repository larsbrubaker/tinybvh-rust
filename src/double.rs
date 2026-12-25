#![allow(
    clippy::unnecessary_cast,
    reason = "Shared precision sources widen f32 and u32 only in the single-precision build"
)]
// Both precision variants compile the same builder and traversal sources.
use crate::c_api::ray_bits::saturate64 as saturate_rcp;
use crate::hit_ids::set64 as set_hit_ids;
use crate::presplit_leaf::shorten64 as shorten_leaf;
type Float = f64;
type Index = u64;
pub type Vec3 = [Float; 3];
pub type Triangle = [Vec3; 3];
pub const FAR: Float = 1e300;
#[path = "math.rs"]
pub mod math;
#[path = "ray.rs"]
mod ray;
#[path = "sah.rs"]
mod sah;
#[path = "stats.rs"]
mod stats;
#[path = "tree.rs"]
mod tree;
pub use ray::{safe_rcp, Hit, Ray};
pub use tree::{BoundsBvh, Bvh, Node};

#[path = "geometry.rs"]
mod geometry;
pub use geometry::{CustomGeometry, VertexSlice};

#[path = "binned_context.rs"]
mod binned_context;
#[path = "scheduled.rs"]
mod scheduled;
#[path = "sphere.rs"]
mod sphere;
#[path = "sweep.rs"]
pub(crate) mod sweep;

#[path = "instance.rs"]
mod instance;
pub use instance::Instance;

#[path = "maintenance.rs"]
pub(crate) mod maintenance;

#[path = "epo.rs"]
mod epo;

#[path = "hploc.rs"]
mod hploc;

#[path = "triangle.rs"]
mod triangle;

#[path = "wide.rs"]
mod wide;
pub(crate) use wide::SuppliedWide;
pub use wide::{BlockLayout, Mbvh, WideDecode, WideNode, WideOptions};

#[path = "dynamic_wide.rs"]
mod dynamic_wide;
pub use dynamic_wide::{DynamicMbvh, LayoutState, MbvhSlot};

#[path = "verbose.rs"]
mod verbose;
pub use verbose::{VerboseBvh, VerboseNode};

#[path = "fragment.rs"]
mod fragment;
pub use fragment::Fragment;

#[path = "hq.rs"]
pub(crate) mod hq;

#[path = "cpu.rs"]
mod cpu;
pub use cpu::{CacheLine, CpuBvh, DynamicCpuBvh, Tri4Leaf};

#[path = "cache.rs"]
mod cache;
pub use cache::BvhSlot;
#[path = "protocol_binary.rs"]
mod protocol_binary;
pub(crate) use cache::SavedSettings;
pub(crate) use protocol_binary::{ProtocolBinary, ProtocolInput};

#[path = "settings.rs"]
mod settings;
const SUPPLIED_BONSAI: Option<settings::SuppliedBonsai> = None;
const SIMD_PREPARE: Option<settings::SimdPrepare> = None;
const SIMD_BUILD: Option<settings::SimdBuild> = None;

// tbvh_set_build_settings updates the receiver's weights immediately.
// The binary source inside a CPU layout keeps its own build-time weights.
impl Bvh<'_> {
    pub(crate) fn set_protocol_costs(&mut self, costs: crate::SahCosts) {
        self.costs = costs;
    }

    // PrepareBuild replaces triCount with the fragment count after presplitting.
    pub(crate) fn protocol_primitive_count(&self) -> u64 {
        self.tri_count
    }
}
