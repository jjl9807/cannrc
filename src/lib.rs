//! Synchronous CANN execution for f32 buffers and strided tensor views.

mod device;
mod error;
mod ffi;
mod layout;
mod memory;
mod ops;
mod shared;

pub use device::{Device, Runtime};
pub use error::{Error, Result};
pub use layout::TensorLayout;
pub use memory::Buffer;
pub use shared::{SharedBuffer, SharedDevice};
