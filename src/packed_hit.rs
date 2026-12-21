use super::Hit;

/// The first 16 bytes of a packed TinyBVH single-precision intersection.
/// The auxiliary pointer and application storage are excluded. Use the same
/// instance bit count for packing and unpacking. It is external to the record.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C, align(16))]
pub struct PackedHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    /// Instance index in the high bits and primitive index in the low bits.
    pub prim: u32,
}

impl Hit {
    /// Pack the intersection as in TinyBVH with `INST_IDX_BITS` in 1..32.
    /// As with `packed_prim`, excess bits in either index are discarded.
    pub fn pack(self, instance_bits: u32) -> PackedHit {
        PackedHit {
            t: self.t,
            u: self.u,
            v: self.v,
            prim: self.packed_prim(instance_bits),
        }
    }
}

impl PackedHit {
    /// Recover the separate indices. Panics unless `instance_bits` is in 1..32.
    pub fn unpack(self, instance_bits: u32) -> Hit {
        assert!((1..32).contains(&instance_bits));
        let (inst, prim) = crate::partition::unpack(self.prim, 32 - instance_bits);
        Hit {
            t: self.t,
            u: self.u,
            v: self.v,
            prim,
            inst,
        }
    }

    /// Write the native-endian record, preserving the floating-point bits.
    pub fn to_ne_bytes(self) -> [u8; 16] {
        [
            self.t.to_ne_bytes(),
            self.u.to_ne_bytes(),
            self.v.to_ne_bytes(),
            self.prim.to_ne_bytes(),
        ]
        .as_flattened()
        .try_into()
        .unwrap()
    }

    /// Read the native-endian record, preserving the floating-point bits.
    pub fn from_ne_bytes(bytes: [u8; 16]) -> Self {
        let words = bytes.as_chunks::<4>().0;
        Self {
            t: f32::from_ne_bytes(words[0]),
            u: f32::from_ne_bytes(words[1]),
            v: f32::from_ne_bytes(words[2]),
            prim: u32::from_ne_bytes(words[3]),
        }
    }
}
