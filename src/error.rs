use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Cann {
        operation: &'static str,
        code: i32,
    },
    NullHandle(&'static str),
    AlreadyInitialized,
    DeviceInUse {
        active: u32,
        requested: u32,
    },
    WorkerUnavailable,
    InvalidDevice {
        ordinal: u32,
        count: u32,
    },
    DeviceMismatch,
    InvalidLayout(&'static str),
    LengthMismatch {
        lhs: usize,
        rhs: usize,
    },
    SizeOverflow,
    InvalidRange {
        start: usize,
        end: usize,
        len: usize,
    },
    Poisoned,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cann { operation, code } => {
                write!(f, "{operation} failed with CANN status {code}")
            }
            Self::NullHandle(op) => write!(f, "{op} returned a null handle"),
            Self::AlreadyInitialized => write!(f, "CANN can only be initialized once per process"),
            Self::DeviceInUse { active, requested } => write!(
                f,
                "cannot open Ascend device {requested} while device {active} is in use"
            ),
            Self::WorkerUnavailable => write!(f, "CANN worker could not start or has stopped"),
            Self::InvalidDevice { ordinal, count } => {
                write!(f, "invalid device {ordinal} ({count} visible devices)")
            }
            Self::DeviceMismatch => write!(f, "buffers belong to different device contexts"),
            Self::InvalidLayout(reason) => write!(f, "invalid tensor layout: {reason}"),
            Self::LengthMismatch { lhs, rhs } => {
                write!(f, "cannot add vectors of lengths {lhs} and {rhs}")
            }
            Self::SizeOverflow => write!(f, "buffer size exceeds the supported range"),
            Self::InvalidRange { start, end, len } => write!(
                f,
                "invalid range {start}..{end} for a buffer of length {len}"
            ),
            Self::Poisoned => write!(
                f,
                "CANN session is unusable after a synchronization or cleanup failure"
            ),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn check(operation: &'static str, code: i32) -> Result<()> {
    match code {
        0 => Ok(()),
        code => Err(Error::Cann { operation, code }),
    }
}

pub(crate) fn non_null(
    operation: &'static str,
    handle: crate::ffi::Handle,
) -> Result<crate::ffi::Handle> {
    if handle.is_null() {
        Err(Error::NullHandle(operation))
    } else {
        Ok(handle)
    }
}
