use crate::error::{check, non_null};
use crate::{Device, Error, Result, ffi};
use std::{mem, ops::Range, ptr};

/// Owns a device allocation. Empty buffers and zero-byte workspaces carry a null pointer.
pub(crate) struct Allocation<'a> {
    pub(crate) device: &'a Device<'a>,
    pub(crate) ptr: ffi::Handle,
}

impl<'a> Allocation<'a> {
    pub(crate) fn new(device: &'a Device<'a>, bytes: usize) -> Result<Self> {
        device.bind()?;
        let mut ptr = ptr::null_mut();
        if bytes != 0 {
            check("aclrtMalloc", unsafe {
                ffi::aclrtMalloc(&mut ptr, bytes, ffi::ACL_MEM_MALLOC_NORMAL_ONLY)
            })?;
            non_null("aclrtMalloc", ptr)?;
        }
        Ok(Self { device, ptr })
    }
}

impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            self.device
                .cleanup("aclrtFree", || unsafe { ffi::aclrtFree(self.ptr) });
        }
    }
}

/// A contiguous, one-dimensional f32 vector in device memory.
pub struct Buffer<'a> {
    pub(crate) allocation: Allocation<'a>,
    pub(crate) len: usize,
}

fn byte_count(len: usize) -> Result<usize> {
    len.checked_mul(mem::size_of::<f32>())
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or(Error::SizeOverflow)
}

fn byte_range(len: usize, range: Range<usize>) -> Result<(usize, usize)> {
    let Range { start, end } = range;
    if start > end || end > len {
        return Err(Error::InvalidRange { start, end, len });
    }
    Ok((byte_count(start)?, byte_count(end - start)?))
}

impl Device<'_> {
    /// Allocate and zero a vector on the device.
    pub fn zeros(&self, len: usize) -> Result<Buffer<'_>> {
        let mut buffer = Buffer::allocate(self, len)?;
        buffer.zero_range(0..len)?;
        Ok(buffer)
    }

    /// Copy a slice to device memory before returning.
    pub fn upload(&self, values: &[f32]) -> Result<Buffer<'_>> {
        let buffer = Buffer::allocate(self, values.len())?;
        if !values.is_empty() {
            let size = mem::size_of_val(values);
            // The allocation matches the slice byte length and aclrtMemcpy is synchronous.
            check("aclrtMemcpy(H2D)", unsafe {
                ffi::aclrtMemcpy(
                    buffer.allocation.ptr,
                    size,
                    values.as_ptr().cast(),
                    size,
                    ffi::ACL_MEMCPY_HOST_TO_DEVICE,
                )
            })?;
        }
        Ok(buffer)
    }
}

impl<'a> Buffer<'a> {
    pub(crate) fn allocate(device: &'a Device<'a>, len: usize) -> Result<Self> {
        let allocation = Allocation::new(device, byte_count(len)?)?;
        Ok(Self { allocation, len })
    }

    /// Clear a contiguous range of f32 elements on the device.
    pub fn zero_range(&mut self, range: Range<usize>) -> Result<()> {
        let (offset, size) = byte_range(self.len, range)?;
        self.allocation.device.bind()?;
        if size != 0 {
            // The range is inside this allocation. The synchronous fill writes positive f32 zeros.
            let dst = self.allocation.ptr.wrapping_byte_add(offset);
            check("aclrtMemset", unsafe {
                ffi::aclrtMemset(dst, size, 0, size)
            })?;
        }
        Ok(())
    }

    /// Make an independent copy on the same device.
    pub fn try_clone(&self) -> Result<Self> {
        let copy = Self::allocate(self.allocation.device, self.len)?;
        if self.len != 0 {
            let size = byte_count(self.len)?;
            // Both buffers are live, disjoint and bound to the same context.
            check("aclrtMemcpy(D2D)", unsafe {
                ffi::aclrtMemcpy(
                    copy.allocation.ptr,
                    size,
                    self.allocation.ptr,
                    size,
                    ffi::ACL_MEMCPY_DEVICE_TO_DEVICE,
                )
            })?;
        }
        Ok(copy)
    }

    /// Read the entire vector into host memory.
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        self.allocation.device.bind()?;
        let mut values = vec![0f32; self.len];
        if self.len != 0 {
            let size = byte_count(self.len)?;
            // Each public producer initializes all elements and synchronizes before returning.
            check("aclrtMemcpy(D2H)", unsafe {
                ffi::aclrtMemcpy(
                    values.as_mut_ptr().cast(),
                    size,
                    self.allocation.ptr,
                    size,
                    ffi::ACL_MEMCPY_DEVICE_TO_HOST,
                )
            })?;
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_vector_size() {
        assert_eq!(byte_count(0), Ok(0));
        assert_eq!(byte_count(257), Ok(1028));
        assert_eq!(
            byte_count(isize::MAX as usize / 4 + 1),
            Err(Error::SizeOverflow)
        );
        assert_eq!(byte_count(usize::MAX / 4 + 1), Err(Error::SizeOverflow));
    }

    #[test]
    fn fill_range_is_in_elements() {
        assert_eq!(byte_range(9, 3..6), Ok((12, 12)));
        assert_eq!(byte_range(9, 9..9), Ok((36, 0)));
        for (start, end) in [(5, 4), (0, 10), (usize::MAX, usize::MAX)] {
            assert_eq!(
                byte_range(9, start..end),
                Err(Error::InvalidRange { start, end, len: 9 })
            );
        }
    }
}
