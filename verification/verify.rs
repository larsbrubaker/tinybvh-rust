// Only the verification harness needs macro attributes on while loops.
#![feature(proc_macro_hygiene)]
#[path="../demo/scene/src/opacity.rs"]
mod scene_opacity;
#[path="../examples/gltf/obj_index.rs"]
mod obj_index;
#[path="../examples/gltf/rgbe.rs"]
mod rgbe;
#[path="../examples/gltf/texel.rs"]
mod texel;
#[path="../examples/gltf/backref.rs"]
mod backref;
#[path="../demo/scene/src/mixed.rs"]
mod mixed;
#[path="../demo/scene/src/host.rs"]
mod host;
#[path="../src/block_offsets.rs"] mod block_offsets;
#[path="../src/convert_tasks.rs"] mod convert_tasks;
mod emission;
#[path="../src/c_api/index_check.rs"]
mod index_check;
#[path="../src/c_api/storage_init.rs"]
mod storage_init;
#[path="../src/c_api/ray_bits.rs"]
mod ray_bits;
#[path="../src/decode_order.rs"]
mod decode_order;
mod decode_ranges;
#[path="../src/error_buffer.rs"] mod error_buffer;
#[path="../src/fit_count.rs"] mod fit_count;
#[path="../src/spawn_rules.rs"] mod spawn_rules;
#[path="../src/hit_ids.rs"] mod hit_ids;
#[path="../src/hq_tasks.rs"] mod hq_tasks;
#[path="../src/avx_scatter.rs"] mod avx_scatter;
#[path="../src/presplit_leaf.rs"] mod presplit_leaf;
#[path="../src/move_order.rs"] mod move_order;
#[path="../src/optimize_schedule.rs"] mod optimize_schedule;
mod move_claims;
#[path="../src/octant_sort.rs"] mod octant_sort;
#[path="../src/arm_stack.rs"] mod arm_stack;
mod neon_mask;
mod arm_slab;
mod eight_lanes;
mod direct_octants;
#[path="../src/partition.rs"]
mod partition;
#[path="../src/plane_sides.rs"]
mod plane_sides;
#[path="../src/pool_ranges.rs"]
mod pool_ranges;
#[path="../src/sweep_partition.rs"] mod sweep_partition;
#[path="../src/task_slices.rs"] mod task_slices;
mod plane_indices;
mod split_groups;
mod bundle_packets;
mod regular_bins;
#[path="../src/refit_order.rs"]
mod refit_order;
#[path="../src/reload_policy.rs"]
mod reload_policy;
mod reload_triples;
mod cache_records;
mod node_pools;
#[path="../src/wide_state.rs"]
mod wide_state;
mod wide_maps;
mod wide_refit;
#[path="../examples/gpu/sampling.rs"]
mod sampling;
#[path="../examples/gpu2/state.rs"]
mod state;
#[path="../examples/gpu_hair/indices.rs"]
mod hair_indices;
use vstd::prelude::*;
verus! {
// All f32 bit patterns are admissible, including both zero signs and
// NaN payloads. This concerns the integer encoding after the distance sum.
fn octant_lane_round_trip(bits:i32, i:i32)
    requires 0<=i<4,
{
    let key=octant_sort::key(bits,i);
    let lane=octant_sort::lane(key);
    assert(lane == i) by(bit_vector)
        requires 0<=i<4,
            key == (((bits & !7i32) | i) ^ ((((bits & !7i32) | i) >> 31) & 0x7fffffffi32)),
            lane == ((key ^ (key >> 31)) & 3i32);
}
// BVH4_CPU::EmitNode starts each rank word at zero and ORs in a
// two-bit lane per octant. Show that an insertion into a vacant field
// recovers its lane, preserves every other field and leaves all later
// fields vacant when building the word in increasing octant order.
proof fn insert_octant_lane(word:u32, oct:u32, lane:u32, other:u32)
    requires oct < 8, lane < 4, other < 8, other != oct,
        ((word >> (2 * oct)) & 3u32) == 0,
    ensures
        (((word | (lane << (2 * oct))) >> (2 * oct)) & 3u32) == lane,
        (((word | (lane << (2 * oct))) >> (2 * other)) & 3u32)
            == ((word >> (2 * other)) & 3u32),
        (word >> 16) == ((word | (lane << (2 * oct))) >> 16),
{
    assert(((((word | (lane << (2 * oct))) >> (2 * oct)) & 3u32) == lane) &&
        ((((word | (lane << (2 * oct))) >> (2 * other)) & 3u32)
            == ((word >> (2 * other)) & 3u32)) &&
        ((word >> 16) == ((word | (lane << (2 * oct))) >> 16))) by(bit_vector)
        requires oct < 8, lane < 4, other < 8, other != oct,
            ((word >> (2 * oct)) & 3u32) == 0;
}
// For a valid rank permutation, stack deferred hits from low to high
// rank. The direct descent consumes the highest hit, exactly the element
// that pushing all hits and then popping would return.
proof fn direct_descent(mask:u8, rank:u8, other:u8)
    requires mask < 16, rank < 4, other < 4,
        (mask >> rank) == 1,
    ensures
        (mask & (1u8 << rank)) != 0,
        (mask & !(1u8 << rank)) < (1u8 << rank),
        ((mask & !(1u8 << rank)) & (1u8 << other)) != 0
            <==> other < rank && (mask & (1u8 << other)) != 0,
{
    assert(((mask & (1u8 << rank)) != 0) &&
        ((mask & !(1u8 << rank)) < (1u8 << rank)) &&
        (((mask & !(1u8 << rank)) & (1u8 << other)) != 0
            <==> other < rank && (mask & (1u8 << other)) != 0)) by(bit_vector)
        requires mask < 16, rank < 4, other < 4,
            (mask >> rank) == 1;
}

fn reciprocal_root_interval(relative:u32) {
    let (bin,t)=state::interval(relative);
    assert(bin<1024 && t<16384 && (bin<<14 | t)==(relative & 0xffffffu32)
        && bin*32u32+31u32<32768u32) by(bit_vector)
        requires bin==((relative & 0xffffffu32)>>14), t==(relative & 0x3fffu32);
}

fn reciprocal_interval(relative:u32) {
    let (bin,t)=hair_indices::reciprocal_interval(relative);
    assert(bin<1024 && t<8192 && (bin<<13 | t)==(relative & 0x7fffffu32)
        && bin*32u32+31u32<32768u32) by(bit_vector)
        requires bin==((relative & 0x7fffffu32)>>13), t==(relative & 0x1fffu32);
}

fn reduced_sine_interval(key:u32)
    requires key < 0x800000,
{
    let (bin,t)=state::interval(key);
    assert(bin<512 && t<16384 && (bin<<14 | t)==key && bin*32u32+31u32<16384u32) by(bit_vector)
        requires key < 0x800000, bin==((key & 0xffffffu32)>>14), t==(key & 0x3fffu32);
}

fn bounce_fields(primary:u32,depth:u32,flags:u32)
    requires depth < 16, flags < 16,
{
    let w=state::bounce(primary,depth,flags);
    assert(w >> 8 == primary >> 8 && ((w >> 4) & 15u32) == depth && (w & 15u32) == flags) by(bit_vector)
        requires depth < 16, flags < 16, w == (primary & 0xffffff00u32) | (depth << 4) | flags;
}

fn primary_pixel_word(pixel:u32)
    requires pixel < 0x1000000,
{
    let word=state::initial_state(pixel);
    assert(word >> 8 == pixel && ((word >> 4) & 15u32) == 0 && (word & 15u32) == 1) by(bit_vector)
        requires pixel < 0x1000000,word == (pixel << 8) | 1u32;
}

fn check_progress(start: u64, cut: u64, end: u64)
    requires start < cut < end,
{
    let counts = partition::split_counts(start, cut, end);
    assert(counts.is_some());
    let (l, r) = counts.unwrap();
    assert(l + r == end - start);
    assert(l < end - start && r < end - start);
}

fn check_sibling_ranges(start: usize, a: usize, b: usize, len: usize)
    requires 0 < start, start + len - 1 <= usize::MAX,
             0 < a, a+1 < b, b+1 < len,
{
    let first=partition::child_offset(start,a,len);
    let second=partition::child_offset(start,b,len);
    assert(first + 1 < second);
    assert(second + 1 < start + len - 1);
}

fn check_worker_progress(n:usize)
    requires n>=2,
{
    let (left,right)=partition::worker_split(n);
    assert(left+right==n);
    assert(0<left<n && 0<right<n);
}

fn forced_split_progress(n:usize, candidate:usize)
    requires n>=2, candidate<=n,
{
    let cut=partition::forced_cut(n,candidate);
    assert(0<cut<n);
    assert(0<n-cut<n);
    if candidate==n || candidate==0{
        assert(n-cut==cut || n-cut==cut+1);
    }
}

// Every valid split recovers all in-range bits, including on truncation.
fn instance_round_trip(i:u32,p:u32,shift:u32)
    requires 0<shift<32,
{
    let word=partition::pack(i,p,shift);
    let (inst,prim)=partition::unpack(word,shift);
    assert(inst == (i & (u32::MAX >> shift)) &&
           prim == (p & (u32::MAX >> ((32u32-shift) as u32)))) by(bit_vector)
        requires 0<shift<32,
            word == ((i << shift) | (p & (u32::MAX >> ((32u32-shift) as u32)))),
            inst == word >> shift, prim == (word & (u32::MAX >> ((32u32-shift) as u32)));
}

fn packed_word_round_trip(word:u32,shift:u32)
    requires 0<shift<32,
{
    let (i,p)=partition::unpack(word,shift);
    let encoded=partition::pack(i,p,shift);
    assert(encoded==word) by(bit_vector)
        requires 0<shift<32, i == word >> shift,
            p == (word & (u32::MAX >> ((32u32-shift) as u32))),
            encoded == ((i << shift) | (p & (u32::MAX >> ((32u32-shift) as u32))));
}

fn leaf_span_bounded(first:u64,total:u64,left:u64,capacity:u64)
    requires first+total<=capacity,0<left<total,
{
    let (start,len)=partition::right_span(first,total,left);
    assert(first<start && start+len<=capacity);
    assert(left+len==total);
    assert(start==first+left);
}

fn top_tree_pair(node:usize,pairs:usize)
    requires 2<=node<2*(pairs+1),
{
    let (idx,side)=partition::pair_index(node);
    assert(idx<pairs);
    assert(side==0 || side==1);
}

fn hploc_separates_neighbors(a:u64,b:u64,i:u64)
    requires i<u64::MAX,
{
    let delta=partition::morton_delta(a,b,i);
    if a^b==0{
        assert(i^((i+1) as u64)!=0) by(bit_vector)
            requires i<u64::MAX;
    }
    assert(delta!=0);
}

fn map_lookup_fits(bit:u32,words:u32)
    requires bit<32*words,
{
    let (word,shift)=partition::map_bit(bit);
    assert(word<words && shift<32);
}

// Interior microtriangles in row r occupy slots 0..=2*r. Given the
// three truncated barycentric coordinates, the diagonal selects one
// of two orientations. Boundary rounding can put a coordinate outside
// these assumptions. The production lookup also checks the slice end.
proof fn opacity_row(n:int, row:int, col:int, diag:int)
    requires
        0 < n <= 46340, 0 <= row < n, 0 <= col <= row, 0 <= diag < n,
        n-1 <= diag + row - col <= n,
    ensures
        row*row <= row*row + col + diag - (n-1-row) < (row+1)*(row+1),
        (row+1)*(row+1) <= n*n <= 2147483647,
        0 <= row*row + col + diag <= 2147483647,
{
    assert(0 <= col + diag - (n-1-row) <= 2*row);
    assert((row+1)*(row+1) == row*row + 2*row + 1) by(nonlinear_arith);
    assert((row+1)*(row+1) <= n*n && n*n <= 2147483647) by(nonlinear_arith)
        requires 0 <= row < n, n <= 46340;
    assert(0 <= row*row && row*row <= (n-1)*(n-1)) by(nonlinear_arith)
        requires 0 <= row < n;
    assert((n-1)*(n-1) + 2*(n-1) == n*n-1) by(nonlinear_arith);
}

// For an in-range microtriangle, the word belongs to this primitive's
// record and its absolute address fits the slice accepted by Opacity::new.
fn opacity_record(bit:u32, stride:usize, primitive:usize, triangles:usize, len:usize)
    requires stride>0, bit<32*stride, primitive<triangles, triangles<=len/stride,
{
    let (word,shift)=partition::map_bit(bit);
    assert(word<stride && shift<32);
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(len as int, stride as int);
        assert((primitive+1)*stride <= stride*(len/stride)) by(nonlinear_arith)
            requires primitive+1 <= len/stride, stride>0;
        assert(primitive*stride+stride == (primitive+1)*stride) by(nonlinear_arith);
    }
    let base=primitive*stride;
    let address=base+word as usize;
    assert(base<=address && address<base+stride && address<len);
}

fn cache_leaf_limits(count:u32,start:u32,offset:usize){
    if partition::compact_leaf_fits(count,start){
        compact_round_trip(count,start);
    }
    if partition::wide_leaf_fits(count,offset){
        assert(offset as u32 == offset);
        wide_leaf_round_trip(count,offset as u32);
    }
}

fn compact_round_trip(count:u32,start:u32)
    requires count<=127,start<=0xffffff,
{
    let r=partition::compact_leaf(count,start);
    assert(r >> 31 == 1 && (r >> 24) & 127 == count && r & 0xffffff == start) by(bit_vector)
        requires count<=127,start<=0xffffff,
                 r==(0x80000000u32 | (count << 24) | (start & 0xffffffu32));
}

fn wide_leaf_round_trip(count:u32,offset:u32)
    requires count<32768,offset<=65535,
{
    let r=partition::wide_leaf(count,offset);
    assert(r >> 31 == 1 && (r >> 16) & 32767 == count && r & 65535 == offset) by(bit_vector)
        requires count<32768,offset<=65535,
                 r==(0x80000000u32 | (count << 16) | offset);
}

// Compare the unsigned Rust sort key to the signed C++ XOR and shift
// after the centroid sum. Every input bit pattern is admitted.
fn centroid_f64(bits:u64, slot:u64)
    requires slot < 8,
{
    let biased=hq_tasks::centroid_order(bits,true);
    let key=partition::fragment_key(biased,slot);
    assert((key ^ 0x8000000000000000u64) ==
        (((bits ^ ((((bits as i64) >> 63) as u64) & 0x7fffffffffffffffu64)) & !7u64) | slot))
        by(bit_vector)
        requires slot < 8, key == ((biased & !7u64) | slot),
                 biased == (if bits & 0x8000000000000000u64 == 0 { bits ^ 0x8000000000000000u64 } else { !bits });
}
fn centroid_f32(bits:u32, slot:u64)
    requires slot < 8,
{
    let biased=hq_tasks::centroid_order(bits as u64,false);
    let key=partition::fragment_key(biased,slot);
    assert(key <= 0xffffffff && ((key as u32) ^ 0x80000000u32) ==
        (((bits ^ ((((bits as i32) >> 31) as u32) & 0x7fffffffu32)) & !7u32) | (slot as u32)))
        by(bit_vector)
        requires slot < 8, key == ((biased & !7u64) | slot),
                 biased == (if (bits as u64) & 0x80000000u64 == 0 { (bits as u64) ^ 0x80000000u64 } else { (bits as u64) ^ 0xffffffffu64 });
}

fn exact_fragment_order(a:u64,b:u64,x:u64,y:u64)
    requires x<8,y<8,
{
    let lo=partition::fragment_key(a,x);
    let hi=partition::fragment_key(b,y);
    assert(lo & 7 == x && lo >> 3 == a >> 3) by(bit_vector)
        requires x<8,lo==((a & !7u64)|x);
    assert((lo<hi)==(a>>3 < b>>3 || (a>>3 == b>>3 && x<y))) by(bit_vector)
        requires x<8,y<8,lo==((a & !7u64)|x),hi==((b & !7u64)|y);
    assert(a<=0xffffffff ==> lo<=0xffffffff) by(bit_vector)
        requires x<8,lo==((a & !7u64)|x);
}

// The exact two-fragment path compares original slots zero and one
// directly. This also checks the u32 narrowing used by the f32 sweep.
fn exact_pair_tie(a:u64,b:u64) {
    let first=partition::fragment_key(a,0);
    let second=partition::fragment_key(b,1);
    assert((first<second) == (a>>3 <= b>>3) && first != second) by(bit_vector)
        requires first==((a & !7u64)|0u64), second==((b & !7u64)|1u64);
    if a<=0xffffffff && b<=0xffffffff {
        assert(((first as u32)<(second as u32)) == (first<second)) by(bit_vector)
            requires a<=0xffffffff, b<=0xffffffff,
                first==((a & !7u64)|0u64), second==((b & !7u64)|1u64);
    }
}

fn complete_octant(a:u32,b:u32,c:u32,d:u32,k:u32)
    requires a<4, b<4, c<4, d<4, k<4,
{
    if partition::unique_ranks(a,b,c,d) {
        assert(k==a || k==b || k==c || k==d) by(bit_vector)
            requires a<4,b<4,c<4,d<4,k<4,
                     a!=b,a!=c,a!=d,b!=c,b!=d,c!=d;
    }
}

fn packed_cpu_address(block:u32)
    requires block<=0x1fffffff,
{
    let addr=partition::cpu_leaf(block);
    assert(addr >> 29 == 2 && addr & 0x1fffffff == block) by(bit_vector)
        requires block<=0x1fffffff,addr==(block|0x40000000u32);
}

fn cw_leaf_round_trip(start:u8,size:u8)
    requires 1<=size<=3, start+size<=24,
{
    let r=partition::cw_leaf(start,size);
    assert(r & 31 == start && r >> 5 == (1u8 << size)-1) by(bit_vector)
        requires 1<=size<=3,start<=23,
            r==(((if size==1 {1u8} else if size==2 {3u8} else {7u8}) << 5) | start);
    assert((((r >> 5) as u32) << (r & 31)) < 0x1000000u32) by(bit_vector)
        requires 1<=size<=3,start<=23,start+size<=24,
            r & 31 == start, r >> 5 == (1u8 << size)-1;
}

fn cw_bound_round_trip(q:u8){
    let r=partition::cw_bound_bits(q);
    assert(r>>23==127 && (r & 0x7fff)==0 && ((r>>15) as u8)==q) by(bit_vector)
        requires r==(0x3f800000u32 | ((q as u32)<<15));
}

// Both the host and WebGPU traverse the union of these leaf masks.
// Check membership for every possible bit, including interior bits 24..31.
fn cw_leaf_membership(start:u8,size:u8,bit:u8)
    requires 1<=size<=3, start+size<=24, bit<32,
{
    let r=partition::cw_leaf(start,size);
    assert((((((r >> 5) as u32) << (r & 31)) >> bit) & 1 == 1)
        == (start <= bit && bit < start+size)) by(bit_vector)
        requires 1<=size<=3, start<=23, start+size<=24, bit<32,
            r==(((if size==1 {1u8} else if size==2 {3u8} else {7u8}) << 5) | start);
}

fn amd_node_address(block:u32,interior:bool)
    requires block<0x10000000,block&3==0,
{
    let id=partition::amd_address(block,interior);
    assert((id & 7)==(if interior {5u32} else {0u32}) &&
           (id & !7u32)>>1 == block && id!=0xffffffffu32) by(bit_vector)
        requires block<0x10000000,block&3==0,
                 id==((block<<1)|(if interior {5u32} else {0u32}));
}

fn pair_descriptors_disjoint(i:u32,j:u32)
    requires i < j < 8,
{
    let a=partition::pair_offset(i);
    let b=partition::pair_offset(j);
    assert(b+29<=a);
    assert(792<=b && a+29<=1024);
}

fn voxel_address(x:usize,y:usize,z:usize)
    requires x<8,y<8,z<8,
{
    let i=partition::voxel_offset(x,y,z);
    assert(i/32<16);
    assert(i%8==x);
    assert((i/8)%8==y);
    assert(i/64==z);
}

// Assume each child sends exactly one report. A report outside the
// worker range resolves to the same parent in the joined pool.
fn verbose_reports(base:usize, len:usize, parent:usize, total:usize)
    requires parent < total, base+len <= total,
{
    let local = refit_order::verbose_parent(base,parent,len);
    let joined = refit_order::verbose_parent(0,parent,total);
    assert(joined.is_some() && joined.unwrap()==parent);
    if local.is_some(){
        assert(base+local.unwrap()==joined.unwrap());
    }else{
        assert(parent<base || parent>=base+len);
    }
    let mut seen=false;
    let first=refit_order::ready(&mut seen);
    let second=refit_order::ready(&mut seen);
    assert(!first && second);
}

// Two live slots may refer to the same triangle, even in separate
// leaves. An equal-size replacement preserves both addresses. No
// relationship between reference count and mesh size is required.
fn refit_fragments<T: Copy>(ids:&[u64], old_count:usize, moved:&[T],
    a:usize, na:usize, i:usize, b:usize, nb:usize, j:usize)
    requires
        a+na <= ids.len(), i < na, b+nb <= ids.len(), j < nb,
        ids@[a+i] < old_count, ids@[a+i] == ids@[b+j],
        moved.len() == old_count,
{
    let first = refit_order::leaf_ids(ids,a,na);
    let second = refit_order::leaf_ids(ids,b,nb);
    let x = first[i] as usize;
    let y = second[j] as usize;
    assert(x == y && x < moved.len());
    let left = moved[x];
    let right = moved[y];
    assert(left == right);
}

fn worker_refit_order(base:usize,parent:usize,left:usize,len:usize)
    requires base<=parent<base+len, parent<left,
{
    let child=partition::local_children(base,parent,left,len);
    if child.is_some(){
        let i=child.unwrap();
        assert(parent-base<i && i+1<len);
        assert(base+i+1==left+1);
    }else{
        assert(left+1>=base+len);
    }
}

fn octant_key_preserves_lane_and_distance(bits:u32,lane:u32)
    requires lane<8,
{
    let key=partition::octant_key(bits,lane);
    assert(key&7 == lane && key>>3 == bits>>3) by(bit_vector)
        requires lane<8, key==((bits&0xfffffff8)|lane);
}

fn oriented_child_and_frame(base:u32,rotation:u8)
{
    let v=partition::dobb_address(base,rotation);
    assert((v&0xffffff)==(base & 0xffffff) && (v>>24)==rotation as u32) by(bit_vector)
        requires v==((base & 0xffffff) | ((rotation as u32)<<24));
}

fn consecutive_bonsai_cells(start:usize, a:usize, b:usize, len:usize, i:usize, j:usize)
    requires i<a, j<b, start+a+b<=len, len<=u32::MAX,
{
    let (p,n,next)=partition::cell_span(start,a,len);
    let (q,m,end)=partition::cell_span(next,b,len);
    assert(p+n==q && q+m==end && end<=len);
    assert(p+i<q+j<len);
}

fn proportional_hq_split(cap:usize,left:usize,right:usize)
    requires left>0, right>0, left+right<=cap, cap<=u32::MAX,
{
    proof {
        let used=left+right;
        let spare=cap-used;
        let product=spare*left;
        assert(0<=product<=u64::MAX) by(nonlinear_arith)
            requires 0<=spare<=u32::MAX,0<left<=u32::MAX,product==spare*left;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(product,used);
        assert(product/used<=spare) by(nonlinear_arith)
            requires product==spare*left, 0<=spare, 0<left<used,
                product==used*(product/used)+product%used, 0<=product%used;
    }
    let (lc,rc)=partition::hq_capacity(cap,left,right);
    assert(left<=lc<cap && right<=rc<cap && lc+rc==cap);
}

fn exact_fit_pairs(count:u64,limit:u64)
    requires 0<limit<count,
{
    let pairs=partition::fit_pairs(count,limit);
    proof {
        let n=count-1;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n,limit as int);
        assert(limit*pairs<count<=limit*pairs+limit);
    }
}

fn spatial_axis_pruning(mask:u8,smallest:u8,skip:bool)
    requires mask<8,smallest<3,
{
    let chosen=partition::spatial_axes(mask,smallest,skip);
    assert(chosen<8 && (mask!=0 ==> chosen!=0) && (chosen & mask)==chosen &&
        (chosen==mask || (skip && (mask ^ chosen)==(1u8<<smallest)))) by(bit_vector)
        requires mask<8, smallest<3,
            chosen==if skip && (mask & !(1u8<<smallest))!=0 {mask & !(1u8<<smallest)} else {mask};
}

fn visibility_masks(bits:u32,instance:u32,extra:u32) {
    let initial=partition::constructor_mask(bits);
    let filtered=partition::instance_visible(initial,instance);
    let low=partition::instance_visible(bits,instance & 0xffffu32);
    let direct=partition::instance_visible(bits,instance);
    let expanded=partition::instance_visible(bits | extra,instance);
    let added=partition::instance_visible(extra,instance);
    assert(filtered==low && (filtered ==> direct) && expanded==(direct || added)) by(bit_vector)
        requires initial==(bits & 0xffffu32),
            filtered==((initial & instance)!=0),
            low==((bits & (instance & 0xffffu32))!=0),
            direct==((bits & instance)!=0),
            expanded==(((bits | extra) & instance)!=0),
            added==((extra & instance)!=0);
}

// One plus the descendant count is the number of nodes still reachable in
// each pending subtree. The root's budget therefore covers every later
// stack entry. The caller must supply the descendant relation for its tree.
spec fn deferred_work(stack:Seq<usize>, descendants:spec_fn(usize) -> nat) -> nat
    decreases stack.len(),
{
    if stack.len() == 0 { 0 } else {
        1 + descendants(stack.last()) + deferred_work(stack.drop_last(), descendants)
    }
}

proof fn deferred_cost(stack: Seq<usize>, d: spec_fn(usize) -> nat, id:usize)
    ensures deferred_work(stack.push(id),d) == deferred_work(stack,d) + 1 + d(id),
{
    assert(stack.push(id).drop_last() =~= stack);
}

proof fn deferred_bound(stack: Seq<usize>, d: spec_fn(usize) -> nat)
    ensures stack.len() <= deferred_work(stack,d),
    decreases stack.len(),
{
    if stack.len() > 0 {
        deferred_bound(stack.drop_last(),d);
    }
}

// The stack length cannot grow faster than the number of visits.
// Each entry and the current node also contribute at least one unit of
// unvisited work. Together these bound the stack by half the tree size.
proof fn frontier_bound(s: &partition::DeferredNodes, current: usize,
    d:spec_fn(usize) -> nat, visited:nat, nodes:nat)
    requires s.valid(), s.pending().len() <= visited,
        visited + deferred_work(s.pending(),d) + 1 + d(current) <= nodes,
    ensures 2 * s.pending().len() < nodes,
        nodes <= 129 ==> s.spill_len() == 0,
{
    deferred_bound(s.pending(),d);
    s.occupancy();
}

fn root_frontier(root:usize, Ghost(d):Ghost<spec_fn(usize) -> nat>) {
    let s = partition::DeferredNodes::new();
    proof { frontier_bound(&s,root,d,0,1+d(root)); }
}

// The near child is visited immediately. Only a second hit pushes work.
fn descend(s:&mut partition::DeferredNodes, current:usize, near:usize, far:Option<usize>,
    Ghost(d):Ghost<spec_fn(usize) -> nat>, Ghost(visited):Ghost<nat>, Ghost(nodes):Ghost<nat>)
    requires old(s).valid(), old(s).pending().len() <= visited,
        visited + deferred_work(old(s).pending(),d) + 1 + d(current) <= nodes,
        1 + d(near) + (if far.is_some() { 1 + d(far.unwrap()) } else { 0 }) <= d(current),
    ensures final(s).valid(),
        final(s).pending().len() <= visited + 1,
        visited + 1 + deferred_work(final(s).pending(),d) + 1 + d(near) <= nodes,
        2 * final(s).pending().len() < nodes,
        deferred_work(final(s).pending(),d) + 1 + d(near) <
            deferred_work(old(s).pending(),d) + 1 + d(current),
        final(s).pending().len() <= old(s).pending().len() + 1,
        final(s).pending().len() <= deferred_work(old(s).pending(),d) + d(current),
        final(s).pending().len() <= 64 ==> final(s).spill_len() == 0,
{
    if let Some(id) = far {
        s.push(id);
        proof { deferred_cost(old(s).pending(),d,id); }
    }
    proof {
        deferred_bound(s.pending(),d);
        s.occupancy();
        frontier_bound(s,near,d,visited+1,nodes);
    }
}

// Both a leaf and a miss discard the current subtree. Popping a sibling
// transfers exactly its weight from pending to current, preserving LIFO.
fn resume(s:&mut partition::DeferredNodes, current:usize,
    Ghost(d):Ghost<spec_fn(usize) -> nat>, Ghost(visited):Ghost<nat>, Ghost(nodes):Ghost<nat>) -> (r:Option<usize>)
    requires old(s).valid(), old(s).pending().len() <= visited,
        visited + deferred_work(old(s).pending(),d) + 1 + d(current) <= nodes,
    ensures final(s).valid(),
        r.is_none() ==> final(s).pending().len() == 0,
        r.is_some() ==> visited + 1 + deferred_work(final(s).pending(),d) + 1 + d(r.unwrap()) <= nodes,
        r.is_some() ==> 2 * final(s).pending().len() < nodes,
        r.is_some() ==> deferred_work(final(s).pending(),d) + 1 + d(r.unwrap()) <
            deferred_work(old(s).pending(),d) + 1 + d(current),
        final(s).pending().len() <= old(s).pending().len(),
{
    let r = s.pop();
    proof {
        if let Some(id) = r {
            deferred_cost(s.pending(),d,id);
            frontier_bound(s,id,d,visited+1,nodes);
        }
    }
    r
}

// One leaf occupies exactly stride cache lines. A node can start on a
// nonmultiple of stride, so show that division still separates all leaves.
fn leaf_slots(blocks: usize, stride: usize, first: usize, second: usize)
    requires stride == 3 || stride == 5,
        first + stride <= second, second + stride <= blocks,
{
    let len = partition::count_bytes(blocks,stride);
    let a = first / stride;
    let b = second / stride;
    assert(a < b);
    assert(a / 4 < len && b / 4 < len);
    if first + stride == second {
        assert(a+1 == b);
    }
}

proof fn packed_fields(before:u8, after:u8, n:u8, pos:u8, other:u8)
    requires 1<=n<=4, pos<4, other<4,
        ((before >> (2 * pos)) & 3u8) == 0,
        after == before | (((n-1) as u8) << (2 * pos)),
    ensures ((after >> (2 * pos)) & 3u8) + 1 == n,
        pos != other ==> ((before >> (2 * other)) & 3u8) == ((after >> (2 * other)) & 3u8),
{
    assert(((after >> (2u8 * pos)) & 3u8) == (n - 1u8) &&
        (pos == other || ((before >> (2u8 * other)) & 3u8) == ((after >> (2u8 * other)) & 3u8)))
        by(bit_vector)
        requires 1<=n<=4, pos<4, other<4,
            ((before >> (2u8 * pos)) & 3u8) == 0,
            after == before | (((n-1u8) as u8) << (2u8 * pos));
}

// The side table starts zeroed. Writing any fresh field leaves all other
// slots intact, including the three sharing the same byte.
fn packed_count(data:&mut [u8], blocks:usize, stride:usize, block:usize, n:u8, other:usize)
    requires stride == 3 || stride == 5,
        old(data)@.len() == (blocks / stride + 3) / 4,
        block + stride <= blocks, 1<=n<=4,
        other / 4 < old(data)@.len(),
        ((old(data)@[(block / stride) as int / 4] >> (2 * ((block / stride) % 4))) & 3u8) == 0,
{
    let slot = block / stride;
    let original = partition::read_count(data,other);
    partition::write_count(data,slot,n);
    let result = partition::read_count(data,slot);
    let neighbor = partition::read_count(data,other);
    proof {
        let byte = slot as int / 4;
        packed_fields(old(data)@[byte],data@[byte],n,(slot % 4) as u8,(other % 4) as u8);
        assert(result == n);
        assert(slot != other ==> original == neighbor);
    }
}

// Inductive collapse step. A child retains its exact subtree size unless
// it remains an interior node too large to fit. Oversized leaves are
// allowed to retain their original counts until the subsequent split.
fn fit_equivalence(left:u64, right:u64, l:u64, r:u64, limit:u64)
    requires left > 0, right > 0, left + right <= u64::MAX,
        l == left || (l == 0 && left > limit),
        r == right || (r == 0 && right > limit),
{
    let merged = fit_count::merged_count(l,r,limit);
    assert(merged == if left + right <= limit {left + right} else {0});
    assert(merged <= limit);
    assert(merged == 0 ==> left + right > limit);
}

// Model each active MBVH child as either an immediate leaf (None) or
// the already computed block count of an interior subtree (Some). Both
// sizes may be zero. Input order is the child order in both walks.
spec fn child_blocks(c:Seq<Option<u32>>, k:nat, leaf:u32, interiors:bool) -> nat
    decreases k,
{
    if k == 0 { 0 } else {
        let prev = child_blocks(c,(k-1) as nat,leaf,interiors);
        match c[k-1] {
            Some(n) => if interiors { prev + n as nat } else { prev },
            None => if interiors { prev } else { prev + leaf as nat },
        }
    }
}

proof fn prefix_bound(c:Seq<Option<u32>>, k:nat, end:nat, leaf:u32, interiors:bool)
    requires k <= end <= c.len(),
    ensures child_blocks(c,k,leaf,interiors) <= child_blocks(c,end,leaf,interiors),
    decreases end-k,
{
    if k < end {
        prefix_bound(c,k,(end-1) as nat,leaf,interiors);
    }
}

// The serial builder sums all children in order. The parallel builder
// charges leaves to the parent in reverse order, then visits interiors in
// forward order. Compare both walks for any worker origin and parent offset.
fn block_sweeps(children:&[Option<u32>], node:u32, leaf:u32, origin:u32, offset:u32)
    requires origin + offset + node + child_blocks(children@,children@.len(),leaf,false)
        + child_blocks(children@,children@.len(),leaf,true) <= u32::MAX,
{
    let n = children.len();
    let mut size = node;
    let mut i = 0;
    while i < n
        invariant
            n == children@.len(), i <= n,
            size == node + child_blocks(children@,i as nat,leaf,false)
                + child_blocks(children@,i as nat,leaf,true),
            origin + offset + node + child_blocks(children@,n as nat,leaf,false)
                + child_blocks(children@,n as nat,leaf,true) <= u32::MAX,
        decreases n-i,
    {
        proof {
            prefix_bound(children@,(i+1) as nat,n as nat,leaf,false);
            prefix_bound(children@,(i+1) as nat,n as nat,leaf,true);
        }
        let width = match children[i] { Some(w) => w, None => leaf };
        size = block_offsets::advance(size,width);
        i += 1;
    }
    let base = block_offsets::relocate(origin,offset);
    let end = block_offsets::relocate(base,size);
    let mut serial = end;
    let mut header = node;
    while i > 0
        invariant
            n == children@.len(), i <= n,
            base == origin + offset, end == base + size,
            size == node + child_blocks(children@,n as nat,leaf,false)
                + child_blocks(children@,n as nat,leaf,true),
            serial == base + node + child_blocks(children@,n as nat,leaf,false)
                + child_blocks(children@,i as nat,leaf,true),
            header + child_blocks(children@,i as nat,leaf,false)
                == node + child_blocks(children@,n as nat,leaf,false),
        decreases i,
    {
        i -= 1;
        match children[i] {
            None => { header = block_offsets::advance(header,leaf); }
            Some(w) => {
                serial = block_offsets::subtract(serial,w);
                // In the reverse pass this is the absolute child base.
                assert(serial == base + node + child_blocks(children@,n as nat,leaf,false)
                    + child_blocks(children@,i as nat,leaf,true));
            }
        }
    }
    let mut cursor = block_offsets::advance(offset,header);
    let first = block_offsets::relocate(origin,cursor);
    assert(first == serial);
    while i < n
        invariant
            n == children@.len(), i <= n,
            base == origin + offset, end == base + size,
            header == node + child_blocks(children@,n as nat,leaf,false),
            size == header + child_blocks(children@,n as nat,leaf,true),
            cursor == offset + header + child_blocks(children@,i as nat,leaf,true),
        decreases n-i,
    {
        if let Some(w) = children[i] {
            proof { prefix_bound(children@,i as nat,n as nat,leaf,true); }
            let child = block_offsets::relocate(origin,cursor);
            assert(child == base + node + child_blocks(children@,n as nat,leaf,false)
                + child_blocks(children@,i as nat,leaf,true));
            proof { prefix_bound(children@,(i+1) as nat,n as nat,leaf,true); }
            cursor = block_offsets::advance(cursor,w);
            assert(child + w == origin + cursor <= end);
        }
        i += 1;
    }
    let measured = block_offsets::subtract(cursor,offset);
    assert(measured == size);
    let next = block_offsets::advance(base,measured);
    assert(next == end);
}
}
mod vertex_records;
