use super::DeferredNodes;
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_verify)]
impl DeferredNodes {
    // IntersectSphere has no distance sort. Prefer the left child and
    // defer the right child only when both strict box tests succeed.
    #[cfg_attr(verus_keep_ghost, verus_spec(r =>
        requires old(self).valid(), left < usize::MAX,
        ensures final(self).valid(),
            r.is_some() == (a || b),
            a ==> r == Some(left),
            !a && b ==> r == Some((left + 1) as usize),
            a && b ==> final(self).pending() == old(self).pending().push((left + 1) as usize),
            !(a && b) ==> final(self).pending() == old(self).pending(),
    ))]
    #[inline(always)]
    pub(crate) fn sphere_child(&mut self, left: usize, a: bool, b: bool) -> Option<usize> {
        if a {
            if b {
                self.push(left + 1);
            }
            Some(left)
        } else if b {
            Some(left + 1)
        } else {
            None
        }
    }
}
