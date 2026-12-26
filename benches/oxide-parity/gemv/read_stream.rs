//! One aligned 16-byte load per thread and one observable XOR per warp.
use cuda_device::{kernel, ptx_asm, thread};

#[kernel]
pub unsafe fn read_stream(input: *const u32, output: *mut u32) {
    let i = thread::index_1d().get();
    unsafe {
        let (a, b, c, d): (u32, u32, u32, u32);
        let p = input.add(i * 4);
        ptx_asm!("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",out("=r") a,out("=r") b,out("=r") c,out("=r") d,in("l") p);
        let mut value = a ^ b ^ c ^ d;
        let mut level = 0;
        #[unroll]
        while level < 5 {
            let other: u32;
            let offset = 16u32 >> level;
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") other,in("r") value,in("r") offset);
            value ^= other;
            level += 1;
        }
        if i % 32 == 0 {
            *output.add(i / 32) = value;
        }
    }
}
