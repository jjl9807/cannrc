use crate::error::{check, non_null};
use crate::memory::Allocation;
use crate::{Buffer, Device, Error, Result, TensorLayout, ffi};
use std::ptr;

pub(crate) enum BinaryOp {
    Add,
    Matmul,
}

struct Descriptor<'a> {
    device: &'a Device<'a>,
    ptr: ffi::Handle,
    kind: Kind,
}

enum Kind {
    Tensor,
    Scalar,
    Executor,
}

impl<'a> Descriptor<'a> {
    fn scalar(device: &'a Device<'a>, value: &'a mut f32) -> Result<Self> {
        let ptr = unsafe { ffi::aclCreateScalar(ptr::from_mut(value).cast(), ffi::ACL_FLOAT) };
        Ok(Self {
            device,
            ptr: non_null("aclCreateScalar", ptr)?,
            kind: Kind::Scalar,
        })
    }
}

impl Drop for Descriptor<'_> {
    fn drop(&mut self) {
        match self.kind {
            Kind::Tensor => self.device.cleanup("aclDestroyTensor", || unsafe {
                ffi::aclDestroyTensor(self.ptr)
            }),
            Kind::Scalar => self.device.cleanup("aclDestroyScalar", || unsafe {
                ffi::aclDestroyScalar(self.ptr)
            }),
            Kind::Executor => self.device.cleanup("aclDestroyAclOpExecutor", || unsafe {
                ffi::aclDestroyAclOpExecutor(self.ptr)
            }),
        }
    }
}

impl<'a> Buffer<'a> {
    fn tensor<'b>(
        &'b self,
        layout: &'b TensorLayout,
        storage_dims: &'b [i64; 1],
    ) -> Result<Descriptor<'b>> {
        // Represent scalars as one-element vectors for the elementwise kernel.
        let (dims, strides): (&[i64], &[i64]) = if layout.dims.is_empty() {
            (&[1], &[1])
        } else {
            (&layout.dims, &layout.strides)
        };
        // The validated offset is relative to the allocation base. The descriptor borrows the buffer and its metadata through synchronization.
        let tensor = unsafe {
            ffi::aclCreateTensor(
                dims.as_ptr(),
                dims.len() as u64,
                ffi::ACL_FLOAT,
                strides.as_ptr(),
                layout.offset,
                ffi::ACL_FORMAT_ND,
                storage_dims.as_ptr(),
                1,
                self.allocation.ptr,
            )
        };
        Ok(Descriptor {
            device: self.allocation.device,
            ptr: non_null("aclCreateTensor", tensor)?,
            kind: Kind::Tensor,
        })
    }

    /// Add equal-length vectors on one device and wait for the result.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.len != rhs.len {
            return Err(Error::LengthMismatch {
                lhs: self.len,
                rhs: rhs.len,
            });
        }
        let layout = TensorLayout::new(&[self.len], &[1], 0)?;
        self.binary(BinaryOp::Add, rhs, &layout, &layout)
    }

    pub(crate) fn binary(
        &self,
        op: BinaryOp,
        rhs: &Self,
        lhs_layout: &TensorLayout,
        rhs_layout: &TensorLayout,
    ) -> Result<Self> {
        let device = self.allocation.device;
        if !ptr::eq(device, rhs.allocation.device) {
            return Err(Error::DeviceMismatch);
        }
        let (out_layout, len) = match op {
            BinaryOp::Add => {
                if lhs_layout.dims != rhs_layout.dims {
                    return Err(Error::InvalidLayout("add expects equal view shapes"));
                }
                lhs_layout.contiguous()?
            }
            BinaryOp::Matmul => lhs_layout.matmul_output(rhs_layout)?,
        };
        let lhs_storage = lhs_layout.storage_dims(self.len)?;
        let rhs_storage = rhs_layout.storage_dims(rhs.len)?;
        if len == 0 || lhs_layout.dims.contains(&0) {
            // A matrix product with K = 0 can have a nonempty, all-zero result.
            return device.zeros(len);
        }
        let output = Self::allocate(device, len)?;
        {
            let out_storage = out_layout.storage_dims(len)?;
            let lhs = self.tensor(lhs_layout, &lhs_storage)?;
            let rhs = rhs.tensor(rhs_layout, &rhs_storage)?;
            let out = output.tensor(&out_layout, &out_storage)?;
            match op {
                BinaryOp::Add => {
                    let mut value = 1.0f32;
                    let alpha = Descriptor::scalar(device, &mut value)?;
                    execute(
                        device,
                        "aclnnAddGetWorkspaceSize",
                        |bytes, executor| unsafe {
                            ffi::aclnnAddGetWorkspaceSize(
                                lhs.ptr, rhs.ptr, alpha.ptr, out.ptr, bytes, executor,
                            )
                        },
                        "aclnnAdd",
                        ffi::aclnnAdd,
                    )?;
                }
                BinaryOp::Matmul => execute(
                    device,
                    "aclnnMmGetWorkspaceSize",
                    |bytes, executor| unsafe {
                        ffi::aclnnMmGetWorkspaceSize(
                            lhs.ptr,
                            rhs.ptr,
                            out.ptr,
                            ffi::KEEP_DTYPE,
                            bytes,
                            executor,
                        )
                    },
                    "aclnnMm",
                    ffi::aclnnMm,
                )?,
            }
        }
        Ok(output)
    }

    pub(crate) fn relu(&self, layout: &TensorLayout) -> Result<Self> {
        let device = self.allocation.device;
        let storage = layout.storage_dims(self.len)?;
        let (out_layout, len) = layout.contiguous()?;
        let output = Self::allocate(device, len)?;
        if len != 0 {
            let out_storage = out_layout.storage_dims(len)?;
            let input = self.tensor(layout, &storage)?;
            let out = output.tensor(&out_layout, &out_storage)?;
            execute(
                device,
                "aclnnReluGetWorkspaceSize",
                |bytes, executor| unsafe {
                    ffi::aclnnReluGetWorkspaceSize(input.ptr, out.ptr, bytes, executor)
                },
                "aclnnRelu",
                ffi::aclnnRelu,
            )?;
            // aclnnRelu propagates NaN on Ascend 910B2. Match Candle's f32::max(x, 0.) on the independent output.
            execute(
                device,
                "aclnnInplaceNanToNumGetWorkspaceSize",
                |bytes, executor| unsafe {
                    ffi::aclnnInplaceNanToNumGetWorkspaceSize(
                        out.ptr,
                        0.,
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        bytes,
                        executor,
                    )
                },
                "aclnnInplaceNanToNum",
                ffi::aclnnInplaceNanToNum,
            )?;
        }
        Ok(output)
    }
}

// Keep all caller-owned descriptors alive through both phases and stream synchronization.
fn execute(
    device: &Device<'_>,
    query_name: &'static str,
    query: impl FnOnce(&mut u64, &mut ffi::Handle) -> i32,
    op_name: &'static str,
    launch: unsafe extern "C" fn(ffi::Handle, u64, ffi::Handle, ffi::Handle) -> i32,
) -> Result<()> {
    let mut bytes = 0;
    let mut executor = ptr::null_mut();
    check(query_name, query(&mut bytes, &mut executor))?;
    non_null(query_name, executor)?;
    // Take explicit ownership before workspace allocation, which can fail before the second call.
    check("aclSetAclOpExecutorRepeatable", unsafe {
        ffi::aclSetAclOpExecutorRepeatable(executor)
    })?;
    let executor = Descriptor {
        device,
        ptr: executor,
        kind: Kind::Executor,
    };
    let workspace = Allocation::new(
        device,
        usize::try_from(bytes).map_err(|_| Error::SizeOverflow)?,
    )?;
    // Even a failed submission can have queued work. Synchronize before any guard goes out of scope.
    let submission = check(op_name, unsafe {
        launch(workspace.ptr, bytes, executor.ptr, device.stream)
    });
    let completion = device.synchronize();
    submission?;
    completion
}
