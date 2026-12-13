# cannrc

A lightweight Rust wrapper for the CANN runtime and operator libraries on Ascend NPUs.

`cannrc` manages devices, contexts, streams and device memory through AscendCL. It uses ACLNN for addition, two-dimensional matrix multiplication and ReLU. Operations are synchronous and use one device at a time. The direct device API supports byte buffers and contiguous `f32` vectors. ACLNN operators work on `f32` data.

## Choose the native dependencies

The default `aclnn` feature provides `TensorLayout`, addition, matrix multiplication and ReLU. It links `libnnopbase` and `libopapi` in addition to `libascendcl`.

For device and stream management, memory transfers and synchronization with AscendCL alone, disable default features in the consuming crate.

```toml
[dependencies]
cannrc = { git = "https://github.com/jjl9807/cannrc", default-features = false }
```

Both `Runtime` and `SharedDevice` remain available. If another dependency enables `aclnn` on the same package, Cargo combines the features and the operator libraries are required. The optional `kernel` feature provides custom binary loading and synchronous kernel launch through AscendCL. Enable it with `default-features = false, features = ["kernel"]` to use custom kernels with `libascendcl` alone.

## Work with device bytes

`DeviceBuffer` owns initialized device memory and borrows its `Device`. Use `upload_bytes` for an exact copy or `zeroed_bytes` for an empty or zero-filled allocation. Use `upload_bytes_with_capacity` when device code needs a readable tail beyond the host data.

```rust
use cannrc::{Device, Result};

fn round_trip(device: &Device<'_>) -> Result<()> {
    let mut buffer = device.upload_bytes_with_capacity(&[1, 2, 3], 5)?;
    buffer.copy_from_host(1, &[9])?;
    let mut bytes = [0; 5];
    buffer.copy_to_host(0, &mut bytes)?;
    assert_eq!(bytes, [1, 9, 3, 0, 0]);
    Ok(())
}
```

All offsets and ranges on `DeviceBuffer` are in bytes. Its requested capacity includes the zeroed tail. An empty buffer has no address. For nonempty buffers, `address()` borrows the buffer and `get()` returns the numeric device address for argument encoding. A saved integer does not keep the allocation alive. Keep the buffer and its access permissions valid until the device finishes using it.

## Launch a custom kernel

With the `kernel` feature, use `Device::load_binary` to register a trusted image and `Module::function` to look up a kernel by name. Each `Function` keeps its module loaded. Resolve the function and allocate the device argument table once, then reuse both on the session's thread.

```rust
use cannrc::{BinaryMagic, Device, Function, KernelError};
use std::ffi::CStr;
use std::num::NonZeroU32;

/// # Safety
///
/// The image must be trusted and compatible with the selected device, runtime and compute unit.
unsafe fn resolve<'d>(
    device: &'d Device<'d>,
    image: Box<[u8]>,
    magic: BinaryMagic,
    name: &CStr,
) -> Result<Function<'d>, KernelError> {
    // SAFETY: The caller guarantees the image and compute unit match this session.
    let module = unsafe { device.load_binary(image, magic)? };
    module.function(name)
}

/// # Safety
///
/// The nonempty table and block count must match the function ABI. All referenced buffers must belong to this session and retain valid access through completion. The kernel must leave the argument table unchanged.
unsafe fn run(
    function: &Function<'_>,
    table: &mut cannrc::DeviceBuffer<'_>,
    packed: &[u8],
    blocks: NonZeroU32,
) -> Result<(), KernelError> {
    table.copy_from_host(0, packed)?;
    // SAFETY: The caller supplies the launch contract and keeps the referenced allocations alive.
    unsafe { function.launch_sync(blocks, table, packed.len()) }
}
```

Pass the number of valid argument bytes even when the device table has spare capacity. Skip empty work before calling the launcher. A submission error still triggers a synchronization attempt. Inspect `KernelError::Launch` for both outcomes and discard or reinitialize outputs that the kernel may have changed. If completion or unloading cannot be confirmed, the session stops accepting work and retains potentially live resources until process exit. Explicitly close the device to report deferred cleanup errors.

## Run the vector addition example

Install the CANN toolkit, the matching operator package and the Ascend driver. The build script looks for `libascendcl`, `libnnopbase` and `libopapi` under `$ASCEND_HOME_PATH/lib64`. Source the environment script for your installation before building an executable.

```sh
source /usr/local/Ascend/cann/set_env.sh
cargo run --example vector_add -- 0
```

The [example](examples/vector_add.rs) selects device 0, uploads two vectors and checks that their sum is `[5.0, -2.0, 2.0, -3.0, 0.0]`. Pass a different visible device ordinal as the last argument to select another NPU.

## Work with tensor views

`TensorLayout` describes a view using dimensions, strides and a starting offset. Strides and offsets count elements. The following example broadcasts a two-element bias across both rows of a matrix, then applies ReLU before reading the result back to the host.

```rust
use cannrc::{Result, SharedDevice, TensorLayout};

fn main() -> Result<()> {
    let device = SharedDevice::open(0)?;
    let input = device.upload(vec![-2., 3., 4., -5.])?;
    let bias = device.upload(vec![1., -1.])?;

    let matrix = || TensorLayout::new(&[2, 2], &[2, 1], 0);
    let rows = TensorLayout::new(&[2, 2], &[0, 1], 0)?;
    let sum = input.add(&bias, matrix()?, rows)?;
    let output = sum.relu(matrix()?)?;
    assert_eq!(output.to_vec()?, [0., 2., 5., 0.]);
    Ok(())
}
```

`SharedBuffer::add` requires equal logical shapes. A zero stride reuses the same elements across a dimension. `SharedBuffer::matmul` accepts two matrix views shaped `[M, K]` and `[K, N]`, including transposed weights. `SharedBuffer::relu` maps NaN to zero and preserves positive infinity. Each operation returns a new contiguous buffer.

## Resource ownership

Choose one runtime owner per process.

- `Runtime::init()` gives the calling thread control over initialization and shutdown. Open a `Device` with `Runtime::open` and use `Buffer` for contiguous vectors. Drop the buffers before closing the device, then close the runtime. Explicit `close()` calls report cleanup errors.
- `SharedDevice::open` starts a dedicated thread that serializes CANN calls. Handles for the same device share one context and stream. Each `SharedBuffer` keeps its device alive. Dropping the last handle waits for the device to reset. The worker finalizes CANN at normal process exit.

If synchronization fails, stop using the session and exit the process. The wrapper retains resources that the device may still be using.

## Tests

Run the following checks without a CANN installation.

```sh
cargo fmt --all -- --check
cargo check --all-targets
cargo test --lib
cargo test --doc
cargo clippy --all-targets -- -D warnings
cargo check --no-default-features --all-targets
cargo test --no-default-features --lib
cargo test --no-default-features --features kernel
cargo clippy --no-default-features --all-targets -- -D warnings
sh tests/native_dependencies.sh
```

The library tests use a simulated AscendCL memory backend to check byte transfers, initialization, bounds and cleanup on failure. The documentation tests check the ownership rules at compile time.

The [native dependency check](tests/native_dependencies.sh) inspects the CANN libraries requested by the compiler for each feature combination on Linux.

The [vector](tests/vector_add.rs) and [shared device](tests/shared_device.rs) integration tests require the CANN libraries and access to an NPU. Set `CANDLE_CANN_DEVICE` to select the visible device ordinal. Both tests default to device 0.

```sh
source /usr/local/Ascend/cann/set_env.sh
CANDLE_CANN_DEVICE=0 cargo test --test vector_add --test shared_device -- --ignored
```

## License

Licensed under either the [MIT License](LICENSE).
