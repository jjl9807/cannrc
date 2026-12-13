//! AscendCL and ACLNN declarations used by this crate.

use std::ffi::{c_char, c_void};

pub type Handle = *mut c_void;
#[cfg(feature = "aclnn")]
pub const ACL_FLOAT: i32 = 0;
#[cfg(feature = "aclnn")]
pub const ACL_FORMAT_ND: i32 = 2;
#[cfg(feature = "aclnn")]
pub const KEEP_DTYPE: i8 = 0;
pub const ACL_MEM_MALLOC_NORMAL_ONLY: i32 = 2;
pub const ACL_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const ACL_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const ACL_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

#[cfg_attr(not(test), link(name = "ascendcl"))]
unsafe extern "C" {
    pub fn aclInit(config: *const c_char) -> i32;
    pub fn aclFinalize() -> i32;
    pub fn aclrtGetDeviceCount(count: *mut u32) -> i32;
    pub fn aclrtSetDevice(id: i32) -> i32;
    pub fn aclrtResetDevice(id: i32) -> i32;
    pub fn aclrtCreateContext(context: *mut Handle, id: i32) -> i32;
    pub fn aclrtSetCurrentContext(context: Handle) -> i32;
    pub fn aclrtDestroyContext(context: Handle) -> i32;
    pub fn aclrtCreateStream(stream: *mut Handle) -> i32;
    pub fn aclrtSynchronizeStream(stream: Handle) -> i32;
    pub fn aclrtDestroyStream(stream: Handle) -> i32;
    pub fn aclrtMalloc(ptr: *mut Handle, size: usize, policy: i32) -> i32;
    pub fn aclrtFree(ptr: Handle) -> i32;
    pub fn aclrtMemset(dst: Handle, capacity: usize, value: i32, size: usize) -> i32;
    pub fn aclrtMemcpy(
        dst: Handle,
        capacity: usize,
        src: *const c_void,
        size: usize,
        kind: i32,
    ) -> i32;
}

// The magic field occupies the first word of aclrtBinaryLoadOptionValue, a union with uint32_t rsv[4].
#[cfg(feature = "kernel")]
#[repr(C)]
pub struct BinaryLoadOption {
    pub kind: i32,
    pub value: [u32; 4],
}

#[cfg(feature = "kernel")]
#[repr(C)]
pub struct BinaryLoadOptions {
    pub options: *mut BinaryLoadOption,
    pub num_opt: usize,
}

#[cfg(feature = "kernel")]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<BinaryLoadOption>() == 20);
    assert!(align_of::<BinaryLoadOption>() == 4);
    assert!(offset_of!(BinaryLoadOption, value) == 4);
    assert!(size_of::<BinaryLoadOptions>() == 2 * size_of::<usize>());
    assert!(offset_of!(BinaryLoadOptions, num_opt) == size_of::<usize>());
};

#[cfg(feature = "kernel")]
pub const ACL_RT_BINARY_LOAD_OPT_MAGIC: i32 = 2;

#[cfg(feature = "kernel")]
unsafe extern "C" {
    pub fn aclrtBinaryLoadFromData(
        data: *const c_void,
        length: usize,
        options: *const BinaryLoadOptions,
        binary: *mut Handle,
    ) -> i32;
    pub fn aclrtBinaryGetFunction(
        binary: Handle,
        name: *const c_char,
        function: *mut Handle,
    ) -> i32;
    pub fn aclrtBinaryUnLoad(binary: Handle) -> i32;
    pub fn aclrtLaunchKernel(
        function: Handle,
        num_blocks: u32,
        args: *const c_void,
        args_size: usize,
        stream: Handle,
    ) -> i32;
}

#[cfg(feature = "aclnn")]
#[cfg_attr(not(test), link(name = "nnopbase"))]
unsafe extern "C" {
    pub fn aclCreateTensor(
        dims: *const i64,
        rank: u64,
        dtype: i32,
        strides: *const i64,
        offset: i64,
        format: i32,
        storage_dims: *const i64,
        storage_rank: u64,
        data: Handle,
    ) -> Handle;
    pub fn aclDestroyTensor(tensor: *const c_void) -> i32;
    pub fn aclCreateScalar(value: Handle, dtype: i32) -> Handle;
    pub fn aclDestroyScalar(scalar: *const c_void) -> i32;
    pub fn aclSetAclOpExecutorRepeatable(executor: Handle) -> i32;
    pub fn aclDestroyAclOpExecutor(executor: Handle) -> i32;
}

#[cfg(feature = "aclnn")]
#[cfg_attr(not(test), link(name = "opapi"))]
unsafe extern "C" {
    pub fn aclnnAddGetWorkspaceSize(
        lhs: *const c_void,
        rhs: *const c_void,
        alpha: *const c_void,
        out: Handle,
        bytes: *mut u64,
        executor: *mut Handle,
    ) -> i32;
    pub fn aclnnAdd(workspace: Handle, bytes: u64, executor: Handle, stream: Handle) -> i32;
    pub fn aclnnMmGetWorkspaceSize(
        lhs: *const c_void,
        rhs: *const c_void,
        out: Handle,
        cube_math_type: i8,
        bytes: *mut u64,
        executor: *mut Handle,
    ) -> i32;
    pub fn aclnnMm(workspace: Handle, bytes: u64, executor: Handle, stream: Handle) -> i32;
    pub fn aclnnReluGetWorkspaceSize(
        input: *const c_void,
        out: Handle,
        bytes: *mut u64,
        executor: *mut Handle,
    ) -> i32;
    pub fn aclnnRelu(workspace: Handle, bytes: u64, executor: Handle, stream: Handle) -> i32;
    pub fn aclnnInplaceNanToNumGetWorkspaceSize(
        output: Handle,
        nan: f32,
        posinf: f32,
        neginf: f32,
        bytes: *mut u64,
        executor: *mut Handle,
    ) -> i32;
    pub fn aclnnInplaceNanToNum(
        workspace: Handle,
        bytes: u64,
        executor: Handle,
        stream: Handle,
    ) -> i32;
}
