use super::{fail, ray_bits, Code, Layout};

// VALIDATE_RAY sums in the ray's own precision and ignores barycentrics.
// Opposite infinities can invalidate a ray even without any NaN fields.
macro_rules! validate {
    ($ray:ty, $nan:ident) => {
        impl $ray {
            pub(crate) fn validate_protocol(
                &self,
                layout: Layout,
                shadow: bool,
            ) -> Result<(), Code> {
                let [x, y, z] = self.direction;
                let [a, b, c] = self.origin;
                if ray_bits::$nan((x + y + z + self.hit.t + a + b + c).to_bits()) {
                    return Err(invalid(layout, shadow));
                }
                Ok(())
            }
        }
    };
}
validate!(crate::Ray, nan32);
validate!(crate::double::Ray, nan64);

#[cold]
fn invalid(layout: Layout, shadow: bool) -> Code {
    // Locations in the pinned tiny_bvh_base.h are part of the C diagnostic.
    let (closest, any) = match layout {
        Layout::Bvh | Layout::Double => (4573, 4745),
        Layout::Cpu4 | Layout::Cpu4Double => (8277, 8283),
        Layout::Cpu8 => (8289, 8295),
        Layout::Gpu => (5767, 5767),
        Layout::Gpu4 => (6502, 6502),
        Layout::Dobb => (9222, 9298),
        Layout::Amd4 | Layout::Amd8 | Layout::Cw => unreachable!("layout has no ray validation"),
    };
    let line = if shadow { any } else { closest };
    fail(Code::Fatal, &format!("Fatal error in cpp-reference/tiny_bvh_base.h, line {line}:\nInput ray contains NaNs.\n"))
}
