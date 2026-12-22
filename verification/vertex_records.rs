use crate::reload_policy::records_fit;
use vstd::prelude::*;

verus! {

// A valid index can address every coordinate, including the final one,
// without overflowing the platform byte offset.
fn coordinate(bytes:usize,count:usize,stride:usize,size:usize,index:usize,axis:usize)
    requires size==4 || size==8, index<count, axis<3,
{
    if records_fit(bytes,count,stride,3*size) {
        assert(index * stride <= (count-1)*stride) by(nonlinear_arith)
            requires index<count;
        assert(axis*size + size <= 3*size) by(nonlinear_arith)
            requires axis<3;
        let start=index*stride+axis*size;
        let end=start+size;
        assert(end<=bytes);
    }
}
}
