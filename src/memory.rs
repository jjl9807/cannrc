use crate::error::{check, non_null};
use crate::{Device, Error, Result, ffi};
use std::{mem, ops::Range, ptr, slice};

/// Owns a possibly uninitialized device allocation. Empty buffers and zero-byte workspaces carry a null pointer.
pub(crate) struct Allocation<'a> {
    pub(crate) device: &'a Device<'a>,
    pub(crate) ptr: ffi::Handle,
    capacity_bytes: usize,
}

fn check_range(len: usize, Range { start, end }: Range<usize>) -> Result<()> {
    if start > end || end > len {
        return Err(Error::InvalidRange { start, end, len });
    }
    Ok(())
}

impl<'a> Allocation<'a> {
    pub(crate) fn new(device: &'a Device<'a>, bytes: usize) -> Result<Self> {
        if bytes > isize::MAX as usize {
            return Err(Error::SizeOverflow);
        }
        device.bind()?;
        let mut ptr = ptr::null_mut();
        if bytes != 0 {
            // SAFETY: The device context is current and the output slot is valid for one pointer.
            check("aclrtMalloc", unsafe {
                ffi::aclrtMalloc(&mut ptr, bytes, ffi::ACL_MEM_MALLOC_NORMAL_ONLY)
            })?;
            non_null("aclrtMalloc", ptr)?;
        }
        Ok(Self {
            device,
            ptr,
            capacity_bytes: bytes,
        })
    }

    fn initialized(device: &'a Device<'a>, src: &[u8], capacity: usize) -> Result<Self> {
        check_range(capacity, 0..src.len())?;
        let mut allocation = Self::new(device, capacity)?;
        // The allocation already bound the context. Initialize each byte exactly once before publishing it.
        allocation.write_bound(0, src)?;
        allocation.clear_bound(src.len()..capacity)?;
        Ok(allocation)
    }

    fn check_copy(&self, offset: usize, count: usize) -> Result<()> {
        let end = offset.checked_add(count).ok_or(Error::SizeOverflow)?;
        check_range(self.capacity_bytes, offset..end)
    }

    fn write_bound(&mut self, offset: usize, src: &[u8]) -> Result<()> {
        self.check_copy(offset, src.len())?;
        if !src.is_empty() {
            // SAFETY: The checked destination is exclusively borrowed and the source stays live through this synchronous copy.
            check("aclrtMemcpy(H2D)", unsafe {
                ffi::aclrtMemcpy(
                    self.ptr.wrapping_byte_add(offset),
                    self.capacity_bytes - offset,
                    src.as_ptr().cast(),
                    src.len(),
                    ffi::ACL_MEMCPY_HOST_TO_DEVICE,
                )
            })?;
        }
        Ok(())
    }

    fn read_bound(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        self.check_copy(offset, dst.len())?;
        if !dst.is_empty() {
            // SAFETY: Public buffers initialize the entire source before use. The checked copy fits the borrowed destination.
            check("aclrtMemcpy(D2H)", unsafe {
                ffi::aclrtMemcpy(
                    dst.as_mut_ptr().cast(),
                    dst.len(),
                    self.ptr.wrapping_byte_add(offset),
                    dst.len(),
                    ffi::ACL_MEMCPY_DEVICE_TO_HOST,
                )
            })?;
        }
        Ok(())
    }

    fn clear_bound(&mut self, range: Range<usize>) -> Result<()> {
        check_range(self.capacity_bytes, range.clone())?;
        if !range.is_empty() {
            // SAFETY: The checked range lies within this exclusively borrowed allocation in the current context.
            check("aclrtMemset", unsafe {
                ffi::aclrtMemset(
                    self.ptr.wrapping_byte_add(range.start),
                    self.capacity_bytes - range.start,
                    0,
                    range.len(),
                )
            })?;
        }
        Ok(())
    }
}

impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: This owner releases the original allocation once. Cleanup binds its context and skips poisoned sessions.
            self.device
                .cleanup("aclrtFree", || unsafe { ffi::aclrtFree(self.ptr) });
        }
    }
}

/// An initialized byte allocation owned by one device session. All offsets and ranges are in bytes.
///
/// The buffer stays on the thread that owns the session. Transfers and fills complete before returning. Empty ranges at the end are valid. Out-of-bounds ranges return [`Error::InvalidRange`] and arithmetic overflow returns [`Error::SizeOverflow`].
///
/// ```compile_fail,E0277
/// fn require_send<T: Send>() {}
/// require_send::<cannrc::DeviceBuffer<'static>>();
/// ```
pub struct DeviceBuffer<'d>(Allocation<'d>);

/// A borrowed device address for encoding kernel arguments. The address cannot be used to access device memory from the host.
///
/// ```compile_fail,E0505
/// fn release_early(buffer: cannrc::DeviceBuffer<'_>) -> u64 {
///     let address = buffer.address().unwrap();
///     drop(buffer);
///     address.get()
/// }
/// ```
pub struct DeviceAddress<'a>(&'a ffi::Handle);

impl DeviceAddress<'_> {
    /// Return the numeric address. Keep the buffer and its access permissions alive until all device work using this value completes.
    pub fn get(&self) -> u64 {
        self.0.addr() as u64
    }
}

impl Device<'_> {
    /// Allocate `capacity` bytes and initialize them to zero.
    pub fn zeroed_bytes(&self, capacity: usize) -> Result<DeviceBuffer<'_>> {
        self.upload_bytes_with_capacity(&[], capacity)
    }

    /// Copy exactly `src.len()` bytes to a new device buffer.
    pub fn upload_bytes(&self, src: &[u8]) -> Result<DeviceBuffer<'_>> {
        self.upload_bytes_with_capacity(src, src.len())
    }

    /// Copy `src` to a new buffer and zero the remaining bytes. Returns [`Error::InvalidRange`] if the source exceeds the requested capacity.
    pub fn upload_bytes_with_capacity(
        &self,
        src: &[u8],
        capacity: usize,
    ) -> Result<DeviceBuffer<'_>> {
        Allocation::initialized(self, src, capacity).map(DeviceBuffer)
    }
}

impl<'d> DeviceBuffer<'d> {
    #[cfg(feature = "kernel")]
    pub(crate) fn as_device_ptr(&self) -> *const std::ffi::c_void {
        self.0.ptr.cast_const()
    }

    /// The device session that owns this allocation.
    pub fn device(&self) -> &'d Device<'d> {
        self.0.device
    }

    /// The requested capacity in bytes, including any explicitly zeroed tail.
    pub fn capacity_bytes(&self) -> usize {
        self.0.capacity_bytes
    }

    /// Borrow the base address. Empty buffers have no address.
    ///
    /// ```compile_fail,E0502
    /// fn write_while_borrowed(mut buffer: cannrc::DeviceBuffer<'_>) -> u64 {
    ///     let address = buffer.address().unwrap();
    ///     buffer.zero_range(0..1).unwrap();
    ///     address.get()
    /// }
    /// ```
    pub fn address(&self) -> Option<DeviceAddress<'_>> {
        (!self.0.ptr.is_null()).then_some(DeviceAddress(&self.0.ptr))
    }

    /// Replace the bytes starting at `offset` with `src` before returning. A failed device copy may partially update the destination.
    pub fn copy_from_host(&mut self, offset: usize, src: &[u8]) -> Result<()> {
        self.0.device.bind()?;
        self.0.write_bound(offset, src)
    }

    /// Read `dst.len()` bytes starting at `offset` into the host slice before returning.
    pub fn copy_to_host(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        self.0.device.bind()?;
        self.0.read_bound(offset, dst)
    }

    /// Clear a half-open byte range.
    pub fn zero_range(&mut self, bytes: Range<usize>) -> Result<()> {
        self.0.device.bind()?;
        self.0.clear_bound(bytes)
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

fn byte_range(len: usize, range: Range<usize>) -> Result<Range<usize>> {
    check_range(len, range.clone())?;
    Ok(byte_count(range.start)?..byte_count(range.end)?)
}

impl Device<'_> {
    /// Allocate and zero a vector on the device.
    pub fn zeros(&self, len: usize) -> Result<Buffer<'_>> {
        let allocation = Allocation::initialized(self, &[], byte_count(len)?)?;
        Ok(Buffer { allocation, len })
    }

    /// Copy a slice to device memory before returning.
    pub fn upload(&self, values: &[f32]) -> Result<Buffer<'_>> {
        let len = values.len();
        let size = byte_count(len)?;
        // SAFETY: f32 has no padding. The slice covers exactly the initialized bytes of values for the duration of the copy.
        let bytes = unsafe { slice::from_raw_parts(values.as_ptr().cast(), size) };
        let allocation = Allocation::initialized(self, bytes, size)?;
        Ok(Buffer { allocation, len })
    }
}

impl<'a> Buffer<'a> {
    pub(crate) fn allocate(device: &'a Device<'a>, len: usize) -> Result<Self> {
        let allocation = Allocation::new(device, byte_count(len)?)?;
        Ok(Self { allocation, len })
    }

    /// Clear a contiguous range of f32 elements on the device.
    pub fn zero_range(&mut self, range: Range<usize>) -> Result<()> {
        let bytes = byte_range(self.len, range)?;
        self.allocation.device.bind()?;
        self.allocation.clear_bound(bytes)
    }

    /// Make an independent copy on the same device.
    pub fn try_clone(&self) -> Result<Self> {
        let copy = Self::allocate(self.allocation.device, self.len)?;
        let size = self.allocation.capacity_bytes;
        if size != 0 {
            // SAFETY: The two live allocations have identical lengths, are disjoint and belong to the current context.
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
        let size = mem::size_of_val(values.as_slice());
        // SAFETY: Every f32 bit pattern is valid. The exclusive byte slice spans exactly the initialized vector.
        let bytes = unsafe { slice::from_raw_parts_mut(values.as_mut_ptr().cast(), size) };
        self.allocation.read_bound(0, bytes)?;
        Ok(values)
    }
}

#[cfg(test)]
mod range_tests {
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
        assert_eq!(byte_range(9, 3..6), Ok(12..24));
        assert_eq!(byte_range(9, 9..9), Ok(36..36));
        for (start, end) in [(5, 4), (0, 10), (usize::MAX, usize::MAX)] {
            assert_eq!(
                byte_range(9, start..end),
                Err(Error::InvalidRange { start, end, len: 9 })
            );
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
