// Separate image. This entry is resolved only by device-loss-qualification
// and must never be added to a production model module.
use cuda_device::{kernel, ptx_asm};

/// # Safety
/// Only launch in the disposable context of the armed qualification worker.
#[kernel]
pub unsafe fn tritium_qualification_poison_context() {
    unsafe {
        ptx_asm!("trap;", clobber("memory"));
    }
}
