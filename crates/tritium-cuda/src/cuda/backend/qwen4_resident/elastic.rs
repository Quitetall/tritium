//! Reserve one stable CUDA virtual range per KV tensor. Graphs retain the
//! address while the backing grows at a high-water mark. Device only.
use super::*;

pub(super) struct Range {
    pub(super) base: sys::CUdeviceptr,
    stream: Arc<CudaStream>,
    limit: usize,
    stride: usize,
    granule: usize,
    mapped: usize,
    spans: Vec<usize>,
}

fn prop(stream: &CudaStream) -> sys::CUmemAllocationProp {
    sys::CUmemAllocationProp {
        type_: sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE,
        location: sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            __bindgen_anon_1: sys::CUmemLocation_st__bindgen_ty_1 {
                id: stream.context().cu_device(),
            },
        },
        win32HandleMetaData: std::ptr::null_mut(),
        allocFlags: sys::CUmemAllocationProp_st__bindgen_ty_1 {
            compressionType: 0,
            gpuDirectRDMACapable: 0,
            usage: 0,
            reserved: [0; 4],
        },
    }
}
impl Range {
    pub(super) fn reserve(
        stream: &Arc<CudaStream>,
        bytes: usize,
        capacity: usize,
    ) -> Result<Self, BackendError> {
        let mut granule = 0;
        let mut base = 0;
        // SAFETY: valid output storage, device-local properties and no requested address.
        #[allow(unsafe_code)]
        unsafe {
            sys::cuMemGetAllocationGranularity(
                &mut granule,
                &prop(stream),
                sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
            .result()
            .map_err(|e| driver_err("KV granularity", &e))?;
        }
        let limit = bytes
            .checked_next_multiple_of(granule)
            .ok_or_else(|| invalid("KV reservation overflow"))?;
        // SAFETY: limit is a nonzero multiple of the device granule.
        #[allow(unsafe_code)]
        unsafe { sys::cuMemAddressReserve(&mut base, limit, 0, 0, 0).result() }
            .map_err(|e| driver_err("reserve KV", &e))?;
        Ok(Self {
            base,
            stream: stream.clone(),
            limit,
            stride: bytes / capacity,
            granule,
            mapped: 0,
            spans: vec![],
        })
    }

    fn target(&self, end: usize) -> Result<usize, BackendError> {
        end.checked_mul(self.stride)
            .and_then(|n| n.checked_next_multiple_of(self.granule))
            .filter(|&n| n <= self.limit)
            .ok_or_else(|| invalid("KV range overflow"))
    }

    fn grow(&mut self, end: usize) -> Result<(), BackendError> {
        let target = self.target(end)?;
        if target <= self.mapped {
            return Ok(());
        }
        let len = target - self.mapped;
        let addr = self.base + self.mapped as u64;
        let mut handle = 0;
        let properties = prop(&self.stream);
        let access = sys::CUmemAccessDesc {
            location: properties.location,
            flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // SAFETY: the suffix is reserved, aligned, unmapped and owned only by
        // this executor. Release the creation reference after map on both paths.
        #[allow(unsafe_code)]
        unsafe {
            sys::cuMemCreate(&mut handle, len, &properties, 0)
                .result()
                .map_err(|e| driver_err("back KV", &e))?;
            let map = sys::cuMemMap(addr, len, 0, handle, 0).result();
            let _ = sys::cuMemRelease(handle);
            map.map_err(|e| driver_err("map KV", &e))?;
            if let Err(e) = sys::cuMemSetAccess(addr, len, &access, 1).result() {
                let _ = sys::cuMemUnmap(addr, len);
                return Err(driver_err("enable KV", &e));
            }
        }
        self.spans.push(len);
        self.mapped = target;
        Ok(())
    }
}
impl Drop for Range {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        let mut addr = self.base;
        // SAFETY: unmap the exact ranges registered above before releasing VA.
        #[allow(unsafe_code)]
        unsafe {
            for &len in &self.spans {
                let _ = sys::cuMemUnmap(addr, len);
                addr += len as u64;
            }
            let _ = sys::cuMemAddressFree(self.base, self.limit);
        }
    }
}

impl Qwen4Resident {
    /// Current device KV backing in bytes, excluding scratch and index state.
    /// Returns zero for host-resident KV.
    #[must_use]
    pub fn kv_device_bytes(&self) -> usize {
        self._layers
            .iter()
            .flat_map(|l| &l._kv)
            .map(|kv| match kv {
                Kv::Virtual(r) => r.mapped,
                Kv::Device(v) => v.len() * 4,
                Kv::Half(v) | Kv::Int8(v) => v.len() * 2,
                Kv::Host(_) => 0,
            })
            .sum()
    }

    pub(super) fn ensure_kv(&mut self, end: usize) -> Result<(), BackendError> {
        if end > self.max_context {
            return Err(invalid("KV request beyond context"));
        }
        if end <= self.backed_until {
            return Ok(());
        }
        let mut next = self.max_context;
        for kv in self._layers.iter_mut().flat_map(|l| &mut l._kv) {
            if let Kv::Virtual(r) = kv {
                r.grow(end)?;
                next = next.min(r.mapped / r.stride);
            }
        }
        self.backed_until = next;
        Ok(())
    }
}
