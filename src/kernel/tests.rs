use super::*;
use crate::device::test_runtime;
use crate::memory::tests::{Call::*, calls, contains, fail, injected, status};
use std::ffi::{c_char, c_void};

fn load<'d>(device: &'d Device<'_>) -> Result<Module<'d>, KernelError> {
    // SAFETY: The test backend accepts this marker as a complete image and never executes device code.
    unsafe { device.load_binary(Box::new(*b"test"), BinaryMagic::AiCore) }
}

fn launch(
    function: &Function<'_>,
    table: &DeviceBuffer<'_>,
    size: usize,
) -> Result<(), KernelError> {
    // SAFETY: The mock checks a two-byte prefix and never dereferences indirect arguments. Invalid sizes and foreign tables must fail before submission.
    unsafe { function.launch_sync(NonZeroU32::new(7).unwrap(), table, size) }
}

fn error(operation: &'static str) -> Error {
    Error::Cann {
        operation,
        code: 99,
    }
}

#[test]
fn functions_share_one_registration_and_reuse_a_table_prefix() {
    let mut runtime = test_runtime();
    let device = runtime.open(0).unwrap();
    let module = load(&device).unwrap();
    let first = module.function(c"first").unwrap();
    let second = module.function(c"second").unwrap();
    drop(module);
    let mut table = device.upload_bytes(&[1, 2, 3, 4]).unwrap();
    launch(&first, &table, 2).unwrap();
    drop(first);
    table.copy_from_host(0, &[2, 1]).unwrap();
    launch(&second, &table, 2).unwrap();
    assert_eq!(
        calls(),
        [
            Load,
            Lookup,
            Lookup,
            Alloc(4),
            Upload(4),
            Launch,
            Sync,
            Upload(2),
            Launch,
            Sync
        ]
    );
    drop(second);
    assert_eq!(calls(), [Unload]);
}

#[test]
fn rejected_inputs_and_recoverable_errors_do_not_submit() {
    let mut runtime = test_runtime();
    let device = runtime.open(0).unwrap();
    // SAFETY: The empty image is rejected before reaching the mock loader.
    let empty = unsafe { device.load_binary(Box::default(), BinaryMagic::AiCore) };
    assert_eq!(empty.err(), Some(KernelError::EmptyImage));
    fail(Load);
    assert_eq!(
        load(&device).err(),
        Some(error("aclrtBinaryLoadFromData").into())
    );
    let module = load(&device).unwrap();
    assert_eq!(module.function(c"").err(), Some(KernelError::EmptyName));
    fail(Lookup);
    assert_eq!(
        module.function(c"first").err(),
        Some(error("aclrtBinaryGetFunction").into())
    );
    fail(Null);
    assert_eq!(
        module.function(c"first").err(),
        Some(Error::NullHandle("aclrtBinaryGetFunction").into())
    );
    let f = module.function(c"first").unwrap();
    let args = device.zeroed_bytes(4).unwrap();
    assert_eq!(
        calls(),
        [Load, Load, Lookup, Lookup, Lookup, Alloc(4), Fill(4)]
    );
    for size in [0, 5] {
        assert_eq!(
            launch(&f, &args, size),
            Err(KernelError::InvalidArgumentSize { size, capacity: 4 })
        );
    }
    let mut other = test_runtime();
    let foreign = other.open(0).unwrap();
    let empty = foreign.zeroed_bytes(0).unwrap();
    assert_eq!(launch(&f, &empty, 2), Err(Error::DeviceMismatch.into()));
    fail(Bind);
    assert_eq!(
        launch(&f, &args, 2),
        Err(error("aclrtSetCurrentContext").into())
    );
    assert!(calls().is_empty());
}

#[test]
fn submission_errors_still_synchronize_and_unknown_completion_retains_resources() {
    for (submit, sync) in [(true, false), (false, true), (true, true)] {
        let mut runtime = test_runtime();
        let device = runtime.open(0).unwrap();
        let f = load(&device).unwrap().function(c"first").unwrap();
        let args = device.upload_bytes(&[1, 2]).unwrap();
        if submit {
            fail(Launch);
        }
        if sync {
            fail(Sync);
        }
        let completion = error("aclrtSynchronizeStream");
        let expected = if submit {
            KernelError::Launch {
                source: error("aclrtLaunchKernel"),
                sync: sync.then_some(completion),
            }
        } else {
            KernelError::Synchronize(completion)
        };
        assert_eq!(launch(&f, &args, 2), Err(expected));
        assert_eq!(calls(), [Load, Lookup, Alloc(2), Upload(2), Launch, Sync]);
        if sync {
            assert_eq!(launch(&f, &args, 2), Err(Error::Poisoned.into()));
        }
        drop((f, args));
        if sync {
            assert_eq!(device.close(), Err(Error::Poisoned));
            assert_eq!(runtime.close(), Err(Error::Poisoned));
            assert!(calls().is_empty());
        } else {
            device.close().unwrap();
            assert_eq!(calls(), [Unload, Free, Sync]);
        }
    }
}

#[test]
fn losing_the_context_after_submission_prevents_teardown() {
    let mut runtime = test_runtime();
    let device = runtime.open(0).unwrap();
    let f = load(&device).unwrap().function(c"first").unwrap();
    let args = device.upload_bytes(&[1, 2]).unwrap();
    fail(Launch);
    fail(Bind);
    assert_eq!(
        launch(&f, &args, 2),
        Err(KernelError::Launch {
            source: error("aclrtLaunchKernel"),
            sync: Some(error("aclrtSetCurrentContext")),
        })
    );
    drop((args, f));
    assert_eq!(device.close(), Err(Error::Poisoned));
    assert_eq!(runtime.close(), Err(Error::Poisoned));
    assert_eq!(calls(), [Load, Lookup, Alloc(2), Upload(2), Launch]);
}

#[test]
fn uncertain_registration_or_unload_quarantines_and_preserves_the_first_error() {
    for failure in [Null, Bind, Unload] {
        let mut runtime = test_runtime();
        let device = runtime.open(0).unwrap();
        let expected = if failure == Null {
            fail(Null);
            let err = Error::NullHandle("aclrtBinaryLoadFromData");
            assert_eq!(load(&device).err(), Some(err.clone().into()));
            err
        } else {
            let module = load(&device).unwrap();
            if failure == Unload {
                fail(Free);
                drop(device.upload_bytes(&[1]).unwrap());
            }
            fail(failure);
            drop(module);
            if failure == Unload {
                error("aclrtFree")
            } else {
                error("aclrtSetCurrentContext")
            }
        };
        assert_eq!(device.close(), Err(expected));
        assert_eq!(runtime.close(), Err(Error::Poisoned));
        if failure == Unload {
            assert_eq!(calls(), [Load, Alloc(1), Upload(1), Free, Unload]);
        } else {
            assert_eq!(calls(), [Load]);
        }
    }
}

// SAFETY: Unit tests omit native CANN linkage. These four symbols match the private AscendCL declarations and use opaque numeric handles only.
const BINARY: ffi::Handle = ptr::without_provenance_mut(10);

#[unsafe(no_mangle)]
unsafe extern "C" fn aclrtBinaryLoadFromData(
    data: *const c_void,
    len: usize,
    options: *const ffi::BinaryLoadOptions,
    binary: *mut ffi::Handle,
) -> i32 {
    if status(Load) != 0 || len != 4 || options.is_null() {
        return 99;
    }
    // SAFETY: The wrapper supplies the image and a live options record for the entire call.
    let (image, opts) = unsafe {
        (
            std::slice::from_raw_parts(data.cast::<u8>(), len),
            &*options,
        )
    };
    if image != b"test" || opts.num_opt != 1 || opts.options.is_null() {
        return 98;
    }
    // SAFETY: One option and a writable handle slot are borrowed from load_binary.
    unsafe {
        let option = &*opts.options;
        if option.kind != 2 || option.value != [0x4355_4245, 0, 0, 0] {
            return 98;
        }
        if !injected(Null) {
            *binary = BINARY;
        }
    }
    0
}

#[unsafe(no_mangle)]
unsafe extern "C" fn aclrtBinaryGetFunction(
    binary: ffi::Handle,
    name: *const c_char,
    function: *mut ffi::Handle,
) -> i32 {
    if status(Lookup) != 0 || binary != BINARY {
        return 99;
    }
    // SAFETY: Module::function borrows a C string and supplies a writable handle slot.
    unsafe {
        let id = match CStr::from_ptr(name).to_bytes() {
            b"first" => 1,
            b"second" => 2,
            _ => return 98,
        };
        if !injected(Null) {
            *function = ptr::without_provenance_mut(id);
        }
    }
    0
}

#[unsafe(no_mangle)]
unsafe extern "C" fn aclrtLaunchKernel(
    function: ffi::Handle,
    blocks: u32,
    args: *const c_void,
    size: usize,
    stream: ffi::Handle,
) -> i32 {
    if status(Launch) != 0 {
        return 99;
    }
    if blocks != 7 || stream != ptr::dangling_mut() || size != 2 || !contains(args, size) {
        return 98;
    }
    // SAFETY: The table prefix lies within a live mock allocation.
    let prefix = unsafe { args.cast::<[u8; 2]>().read() };
    match (function.addr(), prefix) {
        (1, [1, 2]) | (2, [2, 1]) => 0,
        _ => 98,
    }
}

#[unsafe(no_mangle)]
extern "C" fn aclrtBinaryUnLoad(binary: ffi::Handle) -> i32 {
    if binary != BINARY {
        return 98;
    }
    status(Unload)
}
