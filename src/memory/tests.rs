use crate::{Device, Error, Result, Runtime, ffi};
use Call::*;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::{c_char, c_void};
use std::ptr;

fn bytes(device: &Device<'_>) -> Result<()> {
    {
        let mut empty = device.zeroed_bytes(0)?;
        assert!(empty.address().is_none());
        empty.copy_from_host(0, &[])?;
        empty.copy_to_host(0, &mut [])?;
        empty.zero_range(0..0)?;
        assert!(empty.copy_from_host(1, &[]).is_err());
    }
    assert!(device.upload_bytes_with_capacity(&[1, 2], 1).is_err());
    assert!(matches!(
        device.zeroed_bytes(usize::MAX),
        Err(Error::SizeOverflow)
    ));
    assert!(calls().is_empty());

    let mut buffer = device.upload_bytes_with_capacity(&[1, 2, 3], 5)?;
    assert!(ptr::eq(device, buffer.device()));
    assert_eq!(buffer.capacity_bytes(), 5);
    assert_ne!(buffer.address().unwrap().get(), 0);
    assert_eq!(calls(), [Alloc(5), Upload(3), Fill(2)]);
    let mut data = [0xff; 5];
    buffer.copy_to_host(0, &mut data)?;
    assert_eq!(data, [1, 2, 3, 0, 0]);
    buffer.copy_from_host(2, &[7, 8, 9])?;
    buffer.zero_range(3..4)?;
    buffer.copy_to_host(1, &mut data[..4])?;
    assert_eq!(data, [2, 7, 0, 9, 0]);
    assert_eq!(calls(), [Read(5), Upload(3), Fill(1), Read(4)]);

    buffer.copy_from_host(5, &[])?;
    buffer.zero_range(5..5)?;
    assert!(buffer.copy_from_host(4, &[1, 2]).is_err());
    assert!(buffer.zero_range(4..6).is_err());
    assert_eq!(
        buffer.copy_to_host(usize::MAX, &mut data),
        Err(Error::SizeOverflow)
    );
    drop(buffer);
    assert_eq!(calls(), [Free]);
    Ok(())
}

fn vectors(device: &Device<'_>) -> Result<()> {
    let values = [1.5, -2., 3.];
    let mut buffer = device.upload(&values)?;
    let copy = buffer.try_clone()?;
    buffer.zero_range(1..2)?;
    assert_eq!(copy.to_vec()?, values);
    assert_eq!(buffer.to_vec()?, [1.5, 0., 3.]);
    assert_eq!(device.zeros(2)?.to_vec()?, [0., 0.]);
    Ok(())
}

fn rollback(device: &Device<'_>) {
    fail(Alloc(3));
    assert!(matches!(
        device.zeroed_bytes(3),
        Err(Error::Cann { code: 99, .. })
    ));
    fail(Null);
    assert!(matches!(
        device.zeroed_bytes(3),
        Err(Error::NullHandle("aclrtMalloc"))
    ));
    assert_eq!(calls(), [Alloc(3), Alloc(3)]);

    fail(Upload(1));
    assert!(matches!(
        device.upload_bytes(&[1]),
        Err(Error::Cann { code: 99, .. })
    ));
    assert_eq!(calls(), [Alloc(1), Upload(1), Free]);
    fail(Fill(2));
    assert!(matches!(
        device.upload_bytes_with_capacity(&[1], 3),
        Err(Error::Cann { code: 99, .. })
    ));
    assert_eq!(calls(), [Alloc(3), Upload(1), Fill(2), Free]);
}

// Runtime initialization is process-wide. Exercise normal sessions before poisoning the last one.
#[test]
fn synchronous_device_memory() -> Result<()> {
    let mut runtime = Runtime::init()?;
    let device = runtime.open(0)?;
    bytes(&device)?;
    vectors(&device)?;
    assert!(calls().contains(&Duplicate(12)));
    assert!(MEMORY.with_borrow(Vec::is_empty));
    rollback(&device);
    fail(Free);
    drop(device.upload_bytes(&[1])?);
    assert_eq!(
        device.close(),
        Err(Error::Cann {
            operation: "aclrtFree",
            code: 99
        })
    );
    assert_eq!(calls(), [Alloc(1), Upload(1), Free, Sync]);

    let device = runtime.open(0)?;
    let mut buffer = device.zeroed_bytes(4)?;
    fail(Sync);
    assert!(device.synchronize().is_err());
    assert_eq!(buffer.copy_from_host(0, &[1]), Err(Error::Poisoned));
    assert_eq!(buffer.zero_range(0..0), Err(Error::Poisoned));
    drop(buffer);
    assert_eq!(device.close(), Err(Error::Poisoned));
    assert_eq!(runtime.close(), Err(Error::Poisoned));
    assert_eq!(calls(), [Alloc(4), Fill(4), Sync]);
    Ok(())
}

// SAFETY: Test builds omit the native AscendCL link. These definitions provide the matching C symbols exclusively for the unit test binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    Alloc(usize),
    Null,
    Free,
    Fill(usize),
    Upload(usize),
    Read(usize),
    Duplicate(usize),
    Sync,
    #[cfg(feature = "kernel")]
    Load,
    #[cfg(feature = "kernel")]
    Lookup,
    #[cfg(feature = "kernel")]
    Launch,
    #[cfg(feature = "kernel")]
    Unload,
    #[cfg(feature = "kernel")]
    Bind,
}

thread_local! {
    static MEMORY: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
    static CALLS: RefCell<Vec<Call>> = const { RefCell::new(Vec::new()) };
    static FAIL: RefCell<VecDeque<Call>> = const { RefCell::new(VecDeque::new()) };
}

pub(crate) fn calls() -> Vec<Call> {
    CALLS.take()
}

pub(crate) fn fail(call: Call) {
    FAIL.with_borrow_mut(|queue| queue.push_back(call));
}

pub(crate) fn injected(call: Call) -> bool {
    FAIL.with_borrow_mut(|queue| {
        if queue.front() != Some(&call) {
            return false;
        }
        queue.pop_front();
        true
    })
}

pub(crate) fn status(call: Call) -> i32 {
    CALLS.with_borrow_mut(|calls| calls.push(call));
    if injected(call) {
        return 99;
    }
    0
}

pub(crate) fn contains(ptr: *const c_void, len: usize) -> bool {
    MEMORY.with_borrow(|buffers| {
        buffers.iter().any(|buf| {
            ptr.addr()
                .checked_sub(buf.as_ptr().addr())
                .is_some_and(|offset| offset <= buf.len() && len <= buf.len() - offset)
        })
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn aclrtMalloc(out: *mut ffi::Handle, size: usize, policy: i32) -> i32 {
    if status(Alloc(size)) != 0
        || policy != ffi::ACL_MEM_MALLOC_NORMAL_ONLY
        || !(1..=1024).contains(&size)
    {
        return 99;
    }
    if !injected(Null) {
        let mut bytes = vec![0xa5; size];
        // SAFETY: The wrapper passes an exclusive, initially null handle slot.
        unsafe { *out = bytes.as_mut_ptr().cast() };
        MEMORY.with_borrow_mut(|buffers| buffers.push(bytes));
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn aclrtFree(ptr: ffi::Handle) -> i32 {
    MEMORY.with_borrow_mut(|buffers| buffers.retain(|buf| buf.as_ptr().cast() != ptr));
    status(Free)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn aclrtMemset(dst: ffi::Handle, capacity: usize, value: i32, n: usize) -> i32 {
    if status(Fill(n)) != 0 || capacity < n || !contains(dst, capacity) {
        return 99;
    }
    // SAFETY: The live mock allocation covers the entire destination range.
    unsafe { ptr::write_bytes(dst.cast::<u8>(), value as u8, n) };
    0
}

#[unsafe(no_mangle)]
unsafe extern "C" fn aclrtMemcpy(
    dst: ffi::Handle,
    capacity: usize,
    src: *const c_void,
    n: usize,
    kind: i32,
) -> i32 {
    let call = match kind {
        ffi::ACL_MEMCPY_HOST_TO_DEVICE if contains(dst, capacity) => Upload(n),
        ffi::ACL_MEMCPY_DEVICE_TO_HOST if contains(src, n) && capacity == n => Read(n),
        ffi::ACL_MEMCPY_DEVICE_TO_DEVICE if contains(src, n) && contains(dst, capacity) => {
            Duplicate(n)
        }
        _ => return 99,
    };
    if status(call) != 0 || capacity < n {
        return 99;
    }
    // SAFETY: Mock device ranges were checked above and the wrapper borrows the host slice throughout the synchronous copy.
    unsafe { ptr::copy(src.cast::<u8>(), dst.cast::<u8>(), n) };
    0
}

#[unsafe(no_mangle)]
unsafe extern "C" fn aclrtGetDeviceCount(count: *mut u32) -> i32 {
    // SAFETY: Runtime::open supplies a writable count slot.
    unsafe { *count = 1 };
    0
}

#[unsafe(no_mangle)]
unsafe extern "C" fn aclrtCreateContext(context: *mut ffi::Handle, _: i32) -> i32 {
    // SAFETY: Runtime::open supplies a writable context slot.
    unsafe { *context = ptr::dangling_mut() };
    0
}

#[unsafe(no_mangle)]
unsafe extern "C" fn aclrtCreateStream(stream: *mut ffi::Handle) -> i32 {
    // SAFETY: Runtime::open supplies a writable stream slot.
    unsafe { *stream = ptr::dangling_mut() };
    0
}

#[unsafe(no_mangle)]
extern "C" fn aclrtSynchronizeStream(_: ffi::Handle) -> i32 {
    status(Sync)
}

#[unsafe(no_mangle)]
extern "C" fn aclrtSetCurrentContext(_: ffi::Handle) -> i32 {
    #[cfg(feature = "kernel")]
    if injected(Bind) {
        return 99;
    }
    0
}

macro_rules! succeed {
    ($($name:ident($($arg:ty),*)),* $(,)?) => {$(
        #[unsafe(no_mangle)]
        extern "C" fn $name($(_: $arg),*) -> i32 { 0 }
    )*};
}

succeed!(
    aclInit(*const c_char),
    aclFinalize(),
    aclrtSetDevice(i32),
    aclrtResetDevice(i32),
    aclrtDestroyContext(ffi::Handle),
    aclrtDestroyStream(ffi::Handle),
);
