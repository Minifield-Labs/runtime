// CUDA Driver API virtual memory. Allocation handles and mapped addresses
// have distinct lifetimes: unmap before releasing each handle, VA last.
use super::{CUDA_SUCCESS, ContextHandle, CuDevice, CuDevicePtr, Device, DynLib, ExecutorError, Result, Rc, c_int, c_void, ptr};
use crate::vmm::{CHUNK, compatible, rounded};

#[repr(C)]
#[derive(Clone, Copy)]
struct Location {
    kind: c_int,
    id: CuDevice,
}

#[repr(C)]
struct Properties {
    kind: c_int,
    handle_types: c_int,
    location: Location,
    win32_metadata: *mut c_void,
    allocation_flags: [u8; 8],
}

impl Properties {
    fn pinned(device: CuDevice) -> Self {
        Self {
            kind: 1, // CU_MEM_ALLOCATION_TYPE_PINNED
            handle_types: 0,
            location: Location { kind: 1, id: device }, // CU_MEM_LOCATION_TYPE_DEVICE
            win32_metadata: ptr::null_mut(),
            allocation_flags: [0; 8],
        }
    }
}

#[repr(C)]
struct Access {
    location: Location,
    flags: c_int,
}

type Handle = u64;

#[cfg(test)]
thread_local! {
    static LIVE: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}

#[derive(Clone, Copy)]
pub(super) struct Functions {
    reserve: unsafe extern "C" fn(*mut CuDevicePtr, usize, usize, CuDevicePtr, u64) -> c_int,
    create: unsafe extern "C" fn(*mut Handle, usize, *const Properties, u64) -> c_int,
    map: unsafe extern "C" fn(CuDevicePtr, usize, usize, Handle, u64) -> c_int,
    access: unsafe extern "C" fn(CuDevicePtr, usize, *const Access, usize) -> c_int,
    unmap: unsafe extern "C" fn(CuDevicePtr, usize) -> c_int,
    release: unsafe extern "C" fn(Handle) -> c_int,
    free: unsafe extern "C" fn(CuDevicePtr, usize) -> c_int,
    granularity: unsafe extern "C" fn(*mut usize, *const Properties, c_int) -> c_int,
}

impl Functions {
    pub(super) fn load(lib: &DynLib) -> Option<Self> {
        // SAFETY: signatures match the named CUDA Driver API functions. A
        // partial group must never permit a reservation without a destructor.
        unsafe {
            Some(Self {
                reserve: lib.sym(c"cuMemAddressReserve").ok()?,
                create: lib.sym(c"cuMemCreate").ok()?,
                map: lib.sym(c"cuMemMap").ok()?,
                access: lib.sym(c"cuMemSetAccess").ok()?,
                unmap: lib.sym(c"cuMemUnmap").ok()?,
                release: lib.sym(c"cuMemRelease").ok()?,
                free: lib.sym(c"cuMemAddressFree").ok()?,
                granularity: lib.sym(c"cuMemGetAllocationGranularity").ok()?,
            })
        }
    }
}

fn checked(code: c_int, error: &'static str) -> Result<()> {
    match code {
        CUDA_SUCCESS => Ok(()),
        2 => Err(ExecutorError::ResourceLimit(error)), // CUDA_ERROR_OUT_OF_MEMORY
        _ => Err(ExecutorError::BackendFailure(error)),
    }
}

fn size(bytes: u64) -> Result<usize> {
    usize::try_from(bytes).map_err(|_| ExecutorError::ResourceLimit("CUDA KV exceeds address space"))
}

impl Device {
    #[cfg(test)]
    pub(crate) fn live_vmm_objects() -> (usize, usize, usize) {
        LIVE.get()
    }

    pub(crate) fn memory_info(&self) -> Result<(u64, u64)> {
        self.ctx.make_current()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: both outputs point to writable size_t values.
        checked(unsafe { (self.ctx.fns.cu_mem_get_info)(&raw mut free, &raw mut total) }, "CUDA memory query failed")?;
        Ok((free as u64, total as u64))
    }

    fn virtual_api(&self) -> Result<Option<Functions>> {
        let Some(api) = self.ctx.fns.vmm else { return Ok(None) };
        let mut supported = 0;
        // SAFETY: CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED
        // (102) is queried for the context's own device.
        let code = unsafe { (self.ctx.fns.cu_device_get_attribute)(&raw mut supported, 102, self.ctx.device) };
        if matches!(code, 1 | 801) { return Ok(None); }
        checked(code, "CUDA VMM capability query failed")?;
        if supported == 0 { return Ok(None); }
        let properties = Properties::pinned(self.ctx.device);
        let mut minimum = 0;
        // SAFETY: valid properties; option 0 requests minimum granularity.
        let code = unsafe { (api.granularity)(&raw mut minimum, &raw const properties, 0) };
        if code == 801 { return Ok(None); }
        checked(code, "CUDA VMM granularity query failed")?;
        Ok(compatible(minimum as u64).then_some(api))
    }

    pub(crate) fn reserve_memory(&self, bytes: u64, enable: bool) -> Result<Memory> {
        self.ctx.make_current()?;
        let api = if enable { self.virtual_api()? } else { None };
        let mut base = 0;
        let capacity = if let Some(api) = api {
            let capacity = size(rounded(bytes)?)?;
            // SAFETY: aligned, checked extent. No physical pages are created.
            checked(unsafe { (api.reserve)(&raw mut base, capacity, size(CHUNK)?, 0, 0) }, "CUDA VA reservation failed")?;
            #[cfg(test)]
            LIVE.set((LIVE.get().0 + 1, LIVE.get().1, LIVE.get().2));
            capacity
        } else { size(bytes)? };
        Ok(Memory { ctx: Rc::clone(&self.ctx), api, base, capacity, bytes: 0, chunks: Vec::new(), poisoned: false })
    }
}

struct Chunk {
    handle: Handle,
    address: CuDevicePtr,
    mapped: bool,
}

pub(crate) struct Memory {
    ctx: Rc<ContextHandle>,
    api: Option<Functions>,
    base: CuDevicePtr,
    capacity: usize,
    bytes: u64,
    chunks: Vec<Chunk>,
    poisoned: bool,
}

impl Memory {
    pub(crate) fn is_virtual(&self) -> bool { self.api.is_some() }

    pub(crate) fn quarantined(&self) -> bool { self.poisoned || self.ctx.defer_frees.get() }

    fn grow(&mut self, api: Functions, target: usize) -> Result<()> {
        self.chunks.try_reserve(target - self.chunks.len()).map_err(|_| ExecutorError::ResourceLimit("CUDA KV chunk list exhausted"))?;
        let props = Properties::pinned(self.ctx.device);
        let access = Access { location: props.location, flags: 3 }; // PROT_READWRITE
        let len = size(CHUNK)?;
        while self.chunks.len() < target {
            let address = self.base + (self.chunks.len() as u64) * CHUNK;
            let mut handle = 0;
            // SAFETY: the context is current and properties are fully initialized.
            checked(unsafe { (api.create)(&raw mut handle, len, &raw const props, 0) }, "CUDA physical allocation failed")?;
            self.chunks.push(Chunk { handle, address, mapped: false });
            #[cfg(test)]
            LIVE.set((LIVE.get().0, LIVE.get().1 + 1, LIVE.get().2));
            // SAFETY: the new chunk is within the reserved VA and unmapped.
            checked(unsafe { (api.map)(address, len, 0, handle, 0) }, "CUDA physical mapping failed")?;
            let index = self.chunks.len() - 1;
            self.chunks[index].mapped = true;
            #[cfg(test)]
            LIVE.set((LIVE.get().0, LIVE.get().1, LIVE.get().2 + 1));
            // SAFETY: grant only the owning device access to this exact mapping.
            checked(unsafe { (api.access)(address, len, &raw const access, 1) }, "CUDA mapping access failed")?;
        }
        Ok(())
    }

    fn trim(&mut self, api: Functions, target: usize) -> Result<()> {
        while self.chunks.len() > target {
            let index = self.chunks.len() - 1;
            let chunk = &mut self.chunks[index];
            if chunk.mapped {
                // SAFETY: no pending operation retains this trailing mapping.
                checked(unsafe { (api.unmap)(chunk.address, size(CHUNK)?) }, "CUDA unmap failed")?;
                chunk.mapped = false;
                #[cfg(test)]
                LIVE.set((LIVE.get().0, LIVE.get().1, LIVE.get().2 - 1));
            }
            // SAFETY: exactly one handle is owned by this entry.
            checked(unsafe { (api.release)(chunk.handle) }, "CUDA allocation release failed")?;
            self.chunks.pop();
            #[cfg(test)]
            LIVE.set((LIVE.get().0, LIVE.get().1 - 1, LIVE.get().2));
        }
        Ok(())
    }

    pub(crate) fn resize(&mut self, bytes: u64) -> Result<()> {
        if self.quarantined() { return Err(ExecutorError::BackendFailure("CUDA KV storage quarantined")); }
        if bytes == self.bytes { return Ok(()); }
        if size(bytes)? > self.capacity { return Err(ExecutorError::OutOfBounds("CUDA KV exceeds reservation")); }
        self.ctx.make_current()?;
        let cleanup = if let Some(api) = self.api {
            if !bytes.is_multiple_of(CHUNK) { return Err(ExecutorError::InvalidArgument("unaligned CUDA KV extent")); }
            let target = size(bytes / CHUNK)?;
            let original = self.chunks.len();
            if target > original {
                if let Err(error) = self.grow(api, target) {
                    self.poisoned = self.trim(api, original).is_err();
                    return Err(error);
                }
                Ok(())
            } else { self.trim(api, target) }
        } else if bytes == 0 {
            // SAFETY: this static allocation is no longer pending on the stream.
            let result = checked(unsafe { (self.ctx.fns.cu_mem_free)(self.base) }, "CUDA KV free failed");
            if result.is_ok() { self.base = 0; }
            result
        } else {
            if self.base != 0 || size(bytes)? != self.capacity { return Err(ExecutorError::InvalidArgument("invalid static KV extent")); }
            // SAFETY: capacity is nonzero and fits the host address space.
            checked(unsafe { (self.ctx.fns.cu_mem_alloc)(&raw mut self.base, self.capacity) }, "CUDA static KV allocation failed")?;
            Ok(())
        };
        self.poisoned = cleanup.is_err();
        cleanup?;
        self.bytes = bytes;
        Ok(())
    }

    fn address(&self, offset: u64, bytes: u64) -> Result<u64> {
        let end = offset.checked_add(bytes).ok_or(ExecutorError::Overflow("CUDA KV range overflows"))?;
        if self.quarantined() || end > self.bytes || self.base.checked_add(end).is_none() {
            return Err(ExecutorError::OutOfBounds("CUDA KV range outside mapping"));
        }
        Ok(self.base + offset)
    }

    pub(crate) fn append_pages(&self, data: &mut Vec<u8>, pages: u64, stride: u64) -> Result<()> {
        let bytes = pages.checked_mul(stride).ok_or(ExecutorError::Overflow("CUDA KV table overflows"))?;
        let base = self.address(0, bytes)?;
        for page in 0..pages {
            data.extend_from_slice(&(base + page * stride).to_le_bytes());
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn probe(&self, offset: u64, write: Option<u8>) -> Result<u8> {
        if offset >= self.bytes || self.quarantined() { return Err(ExecutorError::OutOfBounds("KV probe outside mapping")); }
        self.ctx.make_current()?;
        let ptr = self.base + offset;
        let mut value = 0_u8;
        // SAFETY: the byte is mapped. Use synchronous copies for stack data.
        unsafe {
            if let Some(byte) = write {
                checked((self.ctx.fns.cu_memcpy_htod)(ptr, (&raw const byte).cast(), 1), "KV write failed")?;
            }
            checked((self.ctx.fns.cu_memcpy_dtoh)((&raw mut value).cast(), ptr, 1), "KV read failed")?;
        }
        Ok(value)
    }
}

impl Memory {
    pub(crate) fn copy_from(&self, source: &Self, src_offset: u64, dst_offset: u64, bytes: u64) -> Result<()> {
        if !Rc::ptr_eq(&self.ctx, &source.ctx) || self.base == source.base {
            return Err(ExecutorError::OutOfBounds("invalid CUDA KV copy"));
        }
        let src = source.address(src_offset, bytes)?;
        let dst = self.address(dst_offset, bytes)?;
        self.ctx.make_current()?;
        // SAFETY: distinct live slots in the same context, both extents
        // checked above and retained until this stream's event retires.
        checked(unsafe {
            (self.ctx.fns.cu_memcpy_dtod_async)(dst, src, size(bytes)?, self.ctx.stream)
        }, "CUDA KV branch copy failed")
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        if self.quarantined() || self.ctx.make_current().is_err() || self.resize(0).is_err() { return; }
        if let Some(api) = self.api {
            // SAFETY: all mappings have retired, and this owns the entire VA.
            if unsafe { (api.free)(self.base, self.capacity) } == CUDA_SUCCESS {
                #[cfg(test)]
                LIVE.set((LIVE.get().0 - 1, LIVE.get().1, LIVE.get().2));
            } else {
                self.poisoned = true;
            }
        }
    }
}
