//! Custom device binaries and synchronous kernel launches.

use crate::error::{check, non_null};
use crate::{Device, DeviceBuffer, Error, ffi};
use std::{ffi::CStr, fmt, mem, num::NonZeroU32, ptr, rc::Rc};

/// The compute unit encoded in the CANN binary load options. Select the value required by the compiled image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BinaryMagic {
    AiCore = 0x4355_4245,
    VectorCore = 0x4141_5246,
    CubeCore = 0x4149_4343,
}

/// A load, lookup or launch failure. A failed launch can also have a separate synchronization failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelError {
    EmptyImage,
    EmptyName,
    InvalidArgumentSize {
        size: usize,
        capacity: usize,
    },
    /// The operation failed before submitting a kernel.
    Runtime(Error),
    /// Submission failed. A missing synchronization error means the stream was drained successfully.
    Launch {
        source: Error,
        sync: Option<Error>,
    },
    /// Submission succeeded but completion could not be confirmed.
    Synchronize(Error),
}

impl From<Error> for KernelError {
    fn from(error: Error) -> Self {
        Self::Runtime(error)
    }
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyImage => write!(f, "the device binary is empty"),
            Self::EmptyName => write!(f, "the kernel name is empty"),
            Self::InvalidArgumentSize { size, capacity } => write!(
                f,
                "kernel argument size {size} must be positive and fit in {capacity} bytes"
            ),
            Self::Runtime(err) => err.fmt(f),
            Self::Launch { source, sync } => {
                write!(f, "kernel submission failed ({source})")?;
                if let Some(err) = sync {
                    write!(f, " and synchronization failed ({err})")?;
                }
                Ok(())
            }
            Self::Synchronize(err) => write!(f, "kernel completion could not be confirmed ({err})"),
        }
    }
}

impl std::error::Error for KernelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Runtime(err) | Self::Synchronize(err) | Self::Launch { source: err, .. } => {
                Some(err)
            }
            _ => None,
        }
    }
}

struct Loaded<'d> {
    device: &'d Device<'d>,
    handle: ffi::Handle,
    image: Vec<u8>,
}

impl Drop for Loaded<'_> {
    fn drop(&mut self) {
        let result = self.device.bind().and_then(|()| {
            // SAFETY: The last owner holds the image and the sole live registration in its original context. A poisoned device fails the bind above.
            check("aclrtBinaryUnLoad", unsafe {
                ffi::aclrtBinaryUnLoad(self.handle)
            })
        });
        if let Err(err) = result {
            // The runtime may still refer to the host image. Keep it alive through process exit and never retry the unload.
            mem::forget(mem::take(&mut self.image));
            self.device.quarantine(err);
        }
    }
}

/// A loaded binary on one device session. The last module or function releases the registration.
pub struct Module<'d>(Rc<Loaded<'d>>);

/// A resolved kernel that keeps its binary loaded even after the original [`Module`] is dropped.
///
/// Functions stay on the session's thread and borrow the device through the last use of their registration.
///
/// ```compile_fail,E0277
/// fn require_send<T: Send>() {}
/// require_send::<cannrc::Function<'static>>();
/// ```
///
/// ```compile_fail,E0505
/// unsafe fn close_early(device: cannrc::Device<'_>, image: Box<[u8]>) {
///     // SAFETY: This compile-only example assumes a trusted image compatible with the device.
///     let module = unsafe { device.load_binary(image, cannrc::BinaryMagic::AiCore) }.unwrap();
///     let function = module.function(c"entry").unwrap();
///     drop(module);
///     device.close().unwrap();
///     drop(function);
/// }
/// ```
pub struct Function<'d> {
    module: Rc<Loaded<'d>>,
    handle: ffi::Handle,
}

impl Device<'_> {
    /// Register a device binary in this session's context. The registration owns the host bytes until successful unload.
    ///
    /// # Safety
    ///
    /// The caller must supply a trusted, valid binary compatible with the device, runtime and selected compute unit. Loading, querying and unloading the binary must respect the CANN runtime's resource and memory contracts.
    pub unsafe fn load_binary(
        &self,
        image: Box<[u8]>,
        magic: BinaryMagic,
    ) -> Result<Module<'_>, KernelError> {
        if image.is_empty() {
            return Err(KernelError::EmptyImage);
        }
        self.bind()?;
        // Transfer the storage without copying before exposing its pointer. The private vector is never mutated or resized while registered.
        let image = image.into_vec();
        let mut option = ffi::BinaryLoadOption {
            kind: ffi::ACL_RT_BINARY_LOAD_OPT_MAGIC,
            value: [magic as u32, 0, 0, 0],
        };
        let options = ffi::BinaryLoadOptions {
            options: &mut option,
            num_opt: 1,
        };
        let mut handle = ptr::null_mut();
        // SAFETY: The caller guarantees a compatible image. The option array and output slot are live for this call, and the module retains the backing bytes.
        check("aclrtBinaryLoadFromData", unsafe {
            ffi::aclrtBinaryLoadFromData(image.as_ptr().cast(), image.len(), &options, &mut handle)
        })?;
        if let Err(err) = non_null("aclrtBinaryLoadFromData", handle) {
            // CANN reported a registration but supplied no handle with which to remove it.
            mem::forget(image);
            self.quarantine(err.clone());
            return Err(err.into());
        }
        Ok(Module(Rc::new(Loaded {
            device: self,
            handle,
            image,
        })))
    }
}

impl<'d> Module<'d> {
    /// Look up a named kernel once and reuse it across launches. On failure the module remains available for further queries.
    pub fn function(&self, name: &CStr) -> Result<Function<'d>, KernelError> {
        if name.is_empty() {
            return Err(KernelError::EmptyName);
        }
        self.0.device.bind()?;
        let mut handle = ptr::null_mut();
        // SAFETY: The module is live in its original context, the name is NUL-terminated and the output slot is writable.
        check("aclrtBinaryGetFunction", unsafe {
            ffi::aclrtBinaryGetFunction(self.0.handle, name.as_ptr(), &mut handle)
        })?;
        let handle = non_null("aclrtBinaryGetFunction", handle)?;
        Ok(Function {
            module: Rc::clone(&self.0),
            handle,
        })
    }
}

impl Function<'_> {
    /// Launch on the session's stream using the first `args_size` bytes of the device argument table and wait for completion.
    ///
    /// The table must belong to this session and the prefix must be nonempty. Even a failed submission is followed by a synchronization attempt. Discard or reinitialize any potentially modified output after a failed launch. If synchronization fails, the session is poisoned and the process must exit.
    ///
    /// # Safety
    ///
    /// The caller must match the kernel's ABI and execution requirements, including the block count, argument layout, alignment and all indirect accesses. The kernel must treat the argument table as read-only. Every referenced allocation must belong to this session and remain live with valid read or exclusive write access until completion. The kernel must preserve the initialization and aliasing guarantees of those buffers and must not retain pointers beyond completion. Host pointers and externally managed allocations are unsupported.
    pub unsafe fn launch_sync(
        &self,
        blocks: NonZeroU32,
        args: &DeviceBuffer<'_>,
        args_size: usize,
    ) -> Result<(), KernelError> {
        let device = self.module.device;
        if !ptr::eq(device, args.device()) {
            return Err(Error::DeviceMismatch.into());
        }
        let capacity = args.capacity_bytes();
        if args_size == 0 || args_size > capacity {
            return Err(KernelError::InvalidArgumentSize {
                size: args_size,
                capacity,
            });
        }
        device.bind()?;
        // SAFETY: The function, stream and checked argument prefix belong to this context. The caller guarantees the encoded arguments and their pointees through completion.
        let submission = check("aclrtLaunchKernel", unsafe {
            ffi::aclrtLaunchKernel(
                self.handle,
                blocks.get(),
                args.as_device_ptr(),
                args_size,
                device.stream,
            )
        });
        // Submission errors can leave work in flight. Always drain the stream before propagating either result.
        let completion = device.synchronize();
        match submission {
            Ok(()) => completion.map_err(KernelError::Synchronize),
            Err(source) => Err(KernelError::Launch {
                source,
                sync: completion.err(),
            }),
        }
    }
}

#[cfg(test)]
mod tests;
