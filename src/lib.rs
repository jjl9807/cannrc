//! Synchronous CANN runtime and device memory management.
//!
//! The default `aclnn` feature adds strided tensor views and operators. Enable `kernel` to load and launch custom device binaries. Disable default features to link only against AscendCL.

mod device;
mod error;
mod ffi;
#[cfg(feature = "kernel")]
mod kernel;
#[cfg(feature = "aclnn")]
mod layout;
mod memory;
#[cfg(feature = "aclnn")]
mod ops;
mod shared;

pub use device::{Device, Runtime};
pub use error::{Error, Result};
#[cfg(feature = "kernel")]
pub use kernel::{BinaryMagic, Function, KernelError, Module};
#[cfg(feature = "aclnn")]
pub use layout::TensorLayout;
pub use memory::{Buffer, DeviceAddress, DeviceBuffer};
pub use shared::{SharedBuffer, SharedDevice};
