//! Synchronous CANN runtime and device memory management.
//!
//! The default `aclnn` feature adds strided tensor views and operators. Disable default features to link only against AscendCL.

mod device;
mod error;
mod ffi;
#[cfg(feature = "aclnn")]
mod layout;
mod memory;
#[cfg(feature = "aclnn")]
mod ops;
mod shared;

pub use device::{Device, Runtime};
pub use error::{Error, Result};
#[cfg(feature = "aclnn")]
pub use layout::TensorLayout;
pub use memory::{Buffer, DeviceAddress, DeviceBuffer};
pub use shared::{SharedBuffer, SharedDevice};
