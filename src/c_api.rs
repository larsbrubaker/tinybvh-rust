//! Safe Rust equivalents of the TinyBVH C protocol. These APIs use borrowed
//! geometry and Rust results. They do not link the reference library or export
//! raw pointer entry points.
//!
//! ```
//! use tinybvh_rust::{c_api::{DoubleHandle, Layout, Quality}, double::Ray};
//! let mesh = [[[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]]];
//! let mut tree = DoubleHandle::new(Layout::Double as i32)?;
//! tree.build(&mesh, Quality::Default)?;
//! let mut ray = Ray::new([0.25,0.25,2.], [0.,0.,-1.], 4.);
//! tree.intersect(&mut ray)?;
//! assert_eq!(ray.hit.t, 2.);
//! # Ok::<(), tinybvh_rust::c_api::Code>(())
//! ```
use std::{
    cell::RefCell,
    sync::{Arc, RwLock},
};

// Dispatch edits to packed trees without erasing the compile-time width.
// The single and double protocols support different sets of CPU layouts.
macro_rules! edit_layout {
    ([$($packed:ident),+], [$($extra:ident),*], $tree:expr, $slot:ident => $binary:expr,
        $dest:ident => $replace:expr, $other:ident => $action:expr) => {
        match $tree {
            Tree::Binary($slot) => $binary,
            $(Tree::$extra($other) => $action,)*
            $(Tree::$packed($dest) => $replace,)+
        }
    };
    ([$($packed:ident),+], [$($extra:ident),*], $tree:expr, $slot:ident => $binary:expr,
        $cpu:ident => $present:expr, $absent:expr, $other:ident => $action:expr) => {
        match $tree {
            Tree::Binary($slot) => $binary,
            $(Tree::$extra($other) => $action,)*
            $(Tree::$packed(Some($cpu)) => $present,
              Tree::$packed(None) => $absent,)+
        }
    };
}

pub(crate) mod allocation;
pub use allocation::{HandleAllocator, HandlePart};
mod config;
mod handle;
mod index_check;
pub(crate) mod ray_bits;
mod ray_records;
mod settings;
mod single;
mod storage_init;
mod validation;
pub use crate::shutdown_builtin_pool as shutdown_thread_pool;
pub use config::*;
pub use handle::*;
pub use ray_records::*;
pub use settings::*;
pub use single::*;

/// Layout identifiers in tiny_bvh_c.h.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Layout {
    Bvh = 1,
    Gpu = 2,
    Cpu4 = 3,
    Gpu4 = 4,
    Cpu8 = 5,
    Cw = 6,
    Amd4 = 7,
    Amd8 = 8,
    Dobb = 9,
    Double = 101,
    Cpu4Double = 102,
}

impl Layout {
    pub const fn from_raw(value: i32) -> Option<Self> {
        match value {
            1 => Some(Self::Bvh),
            2 => Some(Self::Gpu),
            3 => Some(Self::Cpu4),
            4 => Some(Self::Gpu4),
            5 => Some(Self::Cpu8),
            6 => Some(Self::Cw),
            7 => Some(Self::Amd4),
            8 => Some(Self::Amd8),
            9 => Some(Self::Dobb),
            101 => Some(Self::Double),
            102 => Some(Self::Cpu4Double),
            _ => None,
        }
    }
}

/// Status values. The C traversal functions negate these on failure.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Code {
    Success = 0,
    InvalidArgument,
    InvalidHandle,
    Unsupported,
    WrongPrecision,
    NotBuilt,
    NotRefittable,
    OutOfMemory,
    Io,
    Fatal,
    Internal,
}

pub const fn result_string(raw: i32) -> &'static str {
    match raw {
        0 => "success",
        1 => "invalid argument",
        2 => "invalid handle",
        3 => "not supported by this layout",
        4 => "wrong precision for this layout",
        5 => "not built",
        6 => "not refittable",
        7 => "out of memory",
        8 => "file error",
        9 => "fatal error in TinyBVH",
        10 => "internal error",
        _ => "unknown result",
    }
}

impl std::fmt::Display for Code {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(result_string(*self as i32))
    }
}
impl std::error::Error for Code {}

thread_local! {
    static LAST: RefCell<([u8; 511], usize)> = const { RefCell::new(([0; 511], 0)) };
}

/// Most recent protocol failure on the calling thread. Success preserves it.
/// Invalid UTF-8 is displayed with replacement characters. For an exact
/// comparison with the C buffer, use [`last_error_bytes`].
pub fn last_error() -> String {
    LAST.with_borrow(|(bytes, len)| String::from_utf8_lossy(&bytes[..*len]).into_owned())
}

/// The calling thread's diagnostic bytes, excluding the terminating zero.
/// C's 511-byte limit can split a UTF-8 character. This is also available
/// inside an error callback, before the next failure on the same thread.
pub fn last_error_bytes() -> Vec<u8> {
    LAST.with_borrow(|(bytes, len)| bytes[..*len].to_vec())
}

/// Captures may hold application state in place of a C userdata pointer.
pub type ErrorCallback = Arc<dyn Fn(Code, &str) + Send + Sync>;
static CALLBACK: RwLock<Option<ErrorCallback>> = RwLock::new(None);

/// Replace the process-wide callback. The handler runs synchronously after
/// the thread-local message is updated, without holding a lock.
pub fn set_error_callback(callback: Option<ErrorCallback>) -> Option<ErrorCallback> {
    std::mem::replace(&mut *CALLBACK.write().unwrap(), callback)
}

pub(crate) fn missing_callbacks() -> Code {
    fail(
        Code::InvalidArgument,
        "traversal: bounds require custom geometry callbacks",
    )
}

fn sah_error(_: crate::convert_tasks::TooDeep) -> Code {
    fail(
        Code::Fatal,
        "Fatal error in cpp-reference/tiny_bvh_base.h, line 3930:\nBVH::SAHCost, tree too deep.\n",
    )
}

fn conversion_error(_: crate::convert_tasks::TooDeep) -> Code {
    fail(Code::Fatal, "Fatal error in cpp-reference/tiny_bvh_base.h, line 6203:\nMBVH::ConvertFrom( .. ), tree too deep.\n")
}

pub(crate) fn fail(code: Code, message: &str) -> Code {
    fail_parts(code, &[message.as_bytes()])
}

fn fail_parts(code: Code, parts: &[&[u8]]) -> Code {
    // Keep an independent copy for a callback that reports a nested error.
    let mut bytes = [0; 511];
    let mut len = 0;
    for part in parts {
        len = crate::error_buffer::append(&mut bytes, len, part);
    }
    LAST.set((bytes, len));
    let callback = CALLBACK.read().unwrap().clone();
    if let Some(handler) = callback {
        handler(code, &String::from_utf8_lossy(&bytes[..len]))
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn thread_errors_and_reentrant_callback() {
        let calls = Arc::new(AtomicUsize::new(0));
        let events = calls.clone();
        let parent = std::thread::current().id();
        assert!(set_error_callback(Some(Arc::new(move |code, text| {
            assert_eq!(last_error(), text);
            assert_eq!(code, Code::Unsupported);
            if std::thread::current().id() != parent {
                assert!(set_error_callback(None).is_some());
            }
            events.fetch_add(1, Ordering::Relaxed);
        })))
        .is_none());
        assert!(DoubleHandle::new(0).is_err());
        let message = last_error();
        std::thread::spawn(|| {
            assert_eq!(last_error(), "");
            assert!(DoubleHandle::new(99).is_err());
            assert!(last_error().contains("99"));
        })
        .join()
        .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(message, last_error());
        assert!(set_error_callback(None).is_none());
    }
}
