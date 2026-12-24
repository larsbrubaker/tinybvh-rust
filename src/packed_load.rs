// Static Load preserves the receiver on invalid files. An allocation
// refusal or conversion stack overflow invalidates a C protocol handle.
use crate::convert_tasks::TooDeep;
use std::io;

pub(crate) type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub(crate) enum Error {
    Io(io::Error),
    Depth(TooDeep),
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<TooDeep> for Error {
    fn from(e: TooDeep) -> Self {
        Self::Depth(e)
    }
}

impl Error {
    pub(crate) fn into_io(self) -> io::Error {
        match self {
            Self::Io(e) => e,
            Self::Depth(_) => {
                io::Error::new(io::ErrorKind::InvalidData, "MBVH conversion stack overflow")
            }
        }
    }
}

// Retain the allocator alongside the live packed data. Ordinary builders
// keep their Vec, so traversal can use the same slice in both cases.
use crate::c_api::{
    allocation::{Header, Pool, Provide, Storage},
    HandlePart,
};
pub(crate) type Allocator<'a> = Option<&'a Storage<Header>>;

pub(crate) struct Data<T>
where
    dyn Pool: Provide<T>,
{
    values: Vec<T>,
    supplied: Option<Box<Storage<T>>>,
}
impl<T> From<Vec<T>> for Data<T>
where
    dyn Pool: Provide<T>,
{
    fn from(values: Vec<T>) -> Self {
        Self {
            values,
            supplied: None,
        }
    }
}
impl<T> Data<T>
where
    dyn Pool: Provide<T>,
{
    pub(crate) fn read(
        items: impl ExactSizeIterator<Item = T>,
        owner: Allocator<'_>,
        part: fn(usize) -> HandlePart,
    ) -> io::Result<Self> {
        let Some(header) = owner else {
            return Ok(items.collect::<Vec<_>>().into());
        };
        let mut storage: Storage<T> = header
            .buffer(part(items.len()))
            .ok_or(io::ErrorKind::OutOfMemory)?;
        storage.vector().extend(items);
        Ok(Self::from_supplied(storage))
    }
    pub(crate) fn from_supplied(mut storage: Storage<T>) -> Self {
        Self {
            values: std::mem::take(storage.vector()),
            supplied: Some(Box::new(storage)),
        }
    }
    // Move the live vector back under its allocation guard for a protocol
    // rebuild. A system vector cannot satisfy a caller-owned request.
    pub(crate) fn into_supplied(mut self, required: usize) -> Option<Storage<T>> {
        // allocatedBlocks records the requested slots. Spare Vec capacity
        // does not permit reuse beyond this limit.
        if !crate::wide_state::reuse_supplied(self.capacity(), required) {
            return None;
        }
        let mut storage = self.supplied.take()?;
        *storage.vector() = std::mem::take(&mut self.values);
        Some(*storage)
    }
    // Ordinary dynamic builds always own a system vector.
    pub(crate) fn take_for_repack(&mut self) -> Vec<T> {
        assert!(self.supplied.is_none());
        std::mem::take(&mut self.values)
    }
    pub(crate) fn capacity(&self) -> usize {
        self.supplied
            .as_ref()
            .map_or(self.values.capacity(), |s| s.slots())
    }
}
impl<T> std::ops::Deref for Data<T>
where
    dyn Pool: Provide<T>,
{
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.values
    }
}
impl<T: std::fmt::Debug> std::fmt::Debug for Data<T>
where
    dyn Pool: Provide<T>,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.values.fmt(f)
    }
}
impl<T> Drop for Data<T>
where
    dyn Pool: Provide<T>,
{
    fn drop(&mut self) {
        if let Some(storage) = &mut self.supplied {
            *storage.vector() = std::mem::take(&mut self.values);
        }
    }
}

#[test]
fn rebuild_uses_requested_slots_and_preserves_storage_identity() {
    use crate::CacheLine;
    let mut storage: Storage<CacheLine> = Storage::scratch(None, HandlePart::CpuLines(9)).unwrap();
    storage.vector().reserve_exact(16);
    storage.vector().resize(5, CacheLine([7; 64]));
    let ptr = storage.as_slice().as_ptr();
    let data = Data::from_supplied(storage);
    assert_eq!(data.capacity(), 9);
    let restored = data.into_supplied(9).unwrap();
    assert_eq!(restored.as_slice().as_ptr(), ptr);
    assert_eq!(restored.as_slice(), &[CacheLine([7; 64]); 5]);
    assert!(Data::from_supplied(restored).into_supplied(10).is_none());
    let ordinary = Data::from(Vec::<CacheLine>::with_capacity(16));
    assert!(ordinary.into_supplied(9).is_none());
}
