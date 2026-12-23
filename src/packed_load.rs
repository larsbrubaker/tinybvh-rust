// Static Load can fail while decoding a file or while collapsing a valid
// binary tree. Only the latter invalidates a C protocol handle.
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
