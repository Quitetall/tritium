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

    fn trim(&mut self, keep: usize) -> Result<(), BackendError> {
        while let Some(&len) = self.spans.last() {
            let begin = self.mapped - len;
            if begin < keep {
                break;
            }
            // SAFETY: caller synchronized the owning stream. Pop only entire
            // trailing mappings, and leave the virtual reservation intact.
            #[allow(unsafe_code)]
            unsafe { sys::cuMemUnmap(self.base + begin as u64, len).result() }
                .map_err(|e| driver_err("trim KV", &e))?;
            self.spans.pop();
            self.mapped = begin;
        }
        Ok(())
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

    /// Release unused elastic suffixes without moving live KV or graph pointers.
    /// After a reset, a zero retain count releases every physical mapping.
    ///
    /// # Errors
    /// Refuses an active speculative transaction, or returns the CUDA error.
    pub fn trim_kv(&mut self, retain: usize) -> Result<usize, BackendError> {
        if self
            .verification
            .as_ref()
            .is_some_and(|v| v.saved.is_some())
        {
            return Err(invalid("cannot reclaim a provisional KV sequence"));
        }
        if !self
            ._layers
            .iter()
            .flat_map(|l| &l._kv)
            .any(|kv| matches!(kv, Kv::Virtual(_)))
        {
            return Ok(0);
        }
        let before = self.kv_device_bytes();
        let end = self.position.max(retain);
        if end >= self.backed_until || before == 0 {
            return Ok(0);
        }
        self.stream
            .synchronize()
            .map_err(|e| driver_err("KV release barrier", &e))?;
        // Conservative even if a later mapping fails to release.
        self.backed_until = end;
        for kv in self._layers.iter_mut().flat_map(|l| &mut l._kv) {
            if let Kv::Virtual(r) = kv {
                r.trim(r.target(end)?)?;
            }
        }
        Ok(before - self.kv_device_bytes())
    }

    /// Check a prospective sequence against current free memory, then back
    /// it before submission. Successful growth never exceeds the tier cap.
    ///
    /// # Errors
    /// Invalid length, insufficient free bytes or a CUDA mapping failure.
    pub fn admit_kv(&mut self, end: usize, reserve: usize) -> Result<(), BackendError> {
        if end > self.max_context {
            return Err(invalid("KV request beyond context"));
        }
        if end <= self.backed_until {
            return Ok(());
        }
        let mut need = 0usize;
        for kv in self._layers.iter().flat_map(|l| &l._kv) {
            if let Kv::Virtual(r) = kv {
                need = need
                    .checked_add(r.target(end)?.saturating_sub(r.mapped))
                    .ok_or_else(|| invalid("KV budget overflow"))?;
            }
        }
        if need > 0 {
            let (free, _) = self
                .stream
                .context()
                .mem_get_info()
                .map_err(|e| driver_err("KV headroom", &e))?;
            if need > free.saturating_sub(reserve) {
                return Err(invalid(format!(
                    "elastic KV needs {need} more bytes with {reserve} reserved, {free} free"
                )));
            }
        }
        self.ensure_kv(end)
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
