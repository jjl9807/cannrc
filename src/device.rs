use crate::error::{check, non_null};
use crate::{Error, Result, ffi};
use std::cell::Cell;
use std::marker::PhantomData;
use std::ptr;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Owns the process-wide CANN runtime. All operations stay on its initializing thread.
pub struct Runtime {
    state: Cell<State>,
    _thread: PhantomData<Rc<()>>,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Ready,
    Open,
    Poisoned,
    Closed,
}

// Kernel tests use thread-local AscendCL mocks with independent sessions, including terminal failures.
#[cfg(all(test, feature = "kernel"))]
pub(crate) fn test_runtime() -> Runtime {
    Runtime {
        state: Cell::new(State::Ready),
        _thread: PhantomData,
    }
}

impl Runtime {
    /// Initialize once per process. The caller must not initialize CANN separately.
    pub fn init() -> Result<Self> {
        if INITIALIZED.swap(true, Ordering::AcqRel) {
            return Err(Error::AlreadyInitialized);
        }
        // A null configuration selects the CANN defaults. Only a successful owner may finalize.
        if let Err(err) = check("aclInit", unsafe { ffi::aclInit(ptr::null()) }) {
            INITIALIZED.store(false, Ordering::Release);
            return Err(err);
        }
        Ok(Self {
            state: Cell::new(State::Ready),
            _thread: PhantomData,
        })
    }

    pub fn device_count(&self) -> Result<u32> {
        if self.state.get() != State::Ready {
            return Err(Error::Poisoned);
        }
        let mut count = 0;
        check("aclrtGetDeviceCount", unsafe {
            ffi::aclrtGetDeviceCount(&mut count)
        })?;
        Ok(count)
    }

    /// Select a visible device and create a private context with a single stream.
    pub fn open(&mut self, ordinal: u32) -> Result<Device<'_>> {
        let id = device_id(ordinal, self.device_count()?)?;
        check("aclrtSetDevice", unsafe { ffi::aclrtSetDevice(id) })?;
        self.state.set(State::Open);
        // Install the rollback guard immediately. Only successfully acquired handles are stored.
        let mut device = Device {
            runtime: self,
            id,
            context: ptr::null_mut(),
            stream: ptr::null_mut(),
            cleanup_error: Cell::new(None),
        };
        let mut context = ptr::null_mut();
        check("aclrtCreateContext", unsafe {
            ffi::aclrtCreateContext(&mut context, id)
        })?;
        device.context = non_null("aclrtCreateContext", context)?;
        device.bind()?;
        let mut stream = ptr::null_mut();
        check("aclrtCreateStream", unsafe {
            ffi::aclrtCreateStream(&mut stream)
        })?;
        device.stream = non_null("aclrtCreateStream", stream)?;
        Ok(device)
    }

    /// Finalize explicitly to receive teardown errors.
    pub fn close(mut self) -> Result<()> {
        self.release()
    }

    fn release(&mut self) -> Result<()> {
        match self.state.replace(State::Closed) {
            State::Ready => check("aclFinalize", unsafe { ffi::aclFinalize() }),
            State::Closed => Ok(()),
            State::Open | State::Poisoned => Err(Error::Poisoned),
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

fn device_id(ordinal: u32, count: u32) -> Result<i32> {
    if ordinal >= count {
        return Err(Error::InvalidDevice { ordinal, count });
    }
    i32::try_from(ordinal).map_err(|_| Error::InvalidDevice { ordinal, count })
}

/// An exclusive device session. Buffers borrow this session and cannot outlive it.
pub struct Device<'r> {
    runtime: &'r Runtime,
    id: i32,
    context: ffi::Handle,
    pub(crate) stream: ffi::Handle,
    cleanup_error: Cell<Option<Error>>,
}

impl Device<'_> {
    pub(crate) fn bind(&self) -> Result<()> {
        if self.runtime.state.get() != State::Open {
            return Err(Error::Poisoned);
        }
        check("aclrtSetCurrentContext", unsafe {
            ffi::aclrtSetCurrentContext(self.context)
        })
    }

    // A destructor cannot return a Result. Save its first failure for the caller of close.
    pub(crate) fn cleanup(&self, operation: &'static str, destroy: impl FnOnce() -> i32) {
        if let Err(err) = self.bind().and_then(|_| check(operation, destroy())) {
            self.record_cleanup_error(err);
        }
    }

    fn record_cleanup_error(&self, err: Error) {
        self.cleanup_error
            .set(self.cleanup_error.take().or(Some(err)));
    }

    // A binary whose registration or removal is uncertain must outlive the session.
    #[cfg(feature = "kernel")]
    pub(crate) fn quarantine(&self, err: Error) {
        self.record_cleanup_error(err);
        self.runtime.state.set(State::Poisoned);
    }

    /// Wait until all submitted work on this session's stream has finished.
    pub fn synchronize(&self) -> Result<()> {
        let result = self.bind().and_then(|_| {
            check("aclrtSynchronizeStream", unsafe {
                ffi::aclrtSynchronizeStream(self.stream)
            })
        });
        if result.is_err() {
            // Completion is unknown. Keep device resources alive until process exit.
            self.runtime.state.set(State::Poisoned);
        }
        result
    }

    /// Release the stream, context and device in dependency order and report deferred cleanup errors.
    pub fn close(mut self) -> Result<()> {
        self.release()
    }

    fn release(&mut self) -> Result<()> {
        match self.runtime.state.get() {
            State::Ready => return Ok(()),
            State::Open => (),
            _ => return Err(self.cleanup_error.take().unwrap_or(Error::Poisoned)),
        }
        if !self.stream.is_null() {
            self.synchronize()?;
        }
        // On teardown failure do not retry a destroy or invalidate a live child resource.
        self.runtime.state.set(State::Poisoned);
        if !self.stream.is_null() {
            check("aclrtDestroyStream", unsafe {
                ffi::aclrtDestroyStream(self.stream)
            })?;
        }
        if !self.context.is_null() {
            check("aclrtDestroyContext", unsafe {
                ffi::aclrtDestroyContext(self.context)
            })?;
        }
        check("aclrtResetDevice", unsafe {
            ffi::aclrtResetDevice(self.id)
        })?;
        self.runtime.state.set(State::Ready);
        self.cleanup_error.take().map_or(Ok(()), Err)
    }
}

impl Drop for Device<'_> {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinal_must_be_visible_and_fit_the_abi() {
        assert_eq!(device_id(0, 1), Ok(0));
        assert_eq!(device_id(7, 8), Ok(7));
        for (ordinal, count) in [(0, 0), (8, 8), (u32::MAX - 1, u32::MAX)] {
            assert_eq!(
                device_id(ordinal, count),
                Err(Error::InvalidDevice { ordinal, count })
            );
        }
    }
}
