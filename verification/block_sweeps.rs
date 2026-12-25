use crate::block_offsets;
use vstd::prelude::*;

verus! {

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
