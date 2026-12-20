//! Standalone cuTile experiment: one 2048-wide Q8_0 row per block.
//! Launch with exactly as many blocks as weight rows. Not a fallback for
//! arbitrary K. Keep the 16-value chain and the lane-zero XOR reduction.
use cutile::compile_api::KernelCompiler;
#[cutile::module]
mod q8 {
    use cutile::core::*;
    #[cutile::entry()]
    unsafe fn q8_2048(codes: *mut i8, scales: *mut f16, input: *mut f32, output: *mut f32) {
        let row = get_tile_block_id().0;
        let codes_ptr: PointerTile<*mut i8, { [] }> = pointer_to_tile(codes);
        let codes_one: PointerTile<*mut i8, { [1] }> = codes_ptr.reshape(shape![1]);
        let codes_lanes: PointerTile<*mut i8, { [32] }> = codes_one.broadcast(shape![32]);
        let scales_ptr: PointerTile<*mut f16, { [] }> = pointer_to_tile(scales);
        let scales_one: PointerTile<*mut f16, { [1] }> = scales_ptr.reshape(shape![1]);
        let scales_lanes: PointerTile<*mut f16, { [32] }> = scales_one.broadcast(shape![32]);
        let input_ptr: PointerTile<*mut f32, { [] }> = pointer_to_tile(input);
        let input_one: PointerTile<*mut f32, { [1] }> = input_ptr.reshape(shape![1]);
        let input_lanes: PointerTile<*mut f32, { [32] }> = input_one.broadcast(shape![32]);
        let output_ptr: PointerTile<*mut f32, { [] }> = pointer_to_tile(output);
        let output_one: PointerTile<*mut f32, { [1] }> = output_ptr.reshape(shape![1]);
        let lanes: Tile<i32, { [32] }> = iota(shape![32]);
        let mut acc: Tile<f32, { [32] }> = constant(0.0f32, shape![32]);
        for chunk in 0..4i32 {
            let ix = lanes + broadcast_scalar(chunk * 32i32, shape![32]);
            let sx =
                ix / broadcast_scalar(2i32, shape![32]) + broadcast_scalar(row * 64i32, shape![32]);
            let sp:PointerTile<*mut f16,{[32]}>=scales_lanes.offset_tile(sx);
            let scale: (Tile<f16, { [32] }>, Token) = load_ptr_tko(
                sp,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                None,
                Latency::<0>,
            );
            let sf: Tile<f32, { [32] }> = convert_tile(scale.0);
            let mut dot: Tile<f32, { [32] }> = constant(0.0f32, shape![32]);
            for j in 0..16i32 {
                let x = ix * broadcast_scalar(16i32, shape![32]) + broadcast_scalar(j, shape![32]);
                let w = x + broadcast_scalar(row * 2048i32, shape![32]);
                let wp:PointerTile<*mut i8,{[32]}>=codes_lanes.offset_tile(w);
                let xp:PointerTile<*mut f32,{[32]}>=input_lanes.offset_tile(x);
                let code: (Tile<i8, { [32] }>, Token) = load_ptr_tko(
                    wp,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<0>,
                );
                let a: (Tile<f32, { [32] }>, Token) = load_ptr_tko(
                    xp,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<0>,
                );
                let wf: Tile<f32, { [32] }> = convert_tile(code.0);
                dot = fma(wf, a.0, dot, rounding::NearestEven, ftz::Disabled);
            }
            acc = fma(sf, dot, acc, rounding::NearestEven, ftz::Disabled);
        }
        let zero: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let one: Tile<i32, { [] }> = scalar_to_tile(1i32);
        let l16: Tile<f32, { [16] }> = extract(acc, [zero]);
        let h16: Tile<f32, { [16] }> = extract(acc, [one]);
        let v16 = l16 + h16;
        let l8: Tile<f32, { [8] }> = extract(v16, [zero]);
        let h8: Tile<f32, { [8] }> = extract(v16, [one]);
        let v8 = l8 + h8;
        let l4: Tile<f32, { [4] }> = extract(v8, [zero]);
        let h4: Tile<f32, { [4] }> = extract(v8, [one]);
        let v4 = l4 + h4;
        let l2: Tile<f32, { [2] }> = extract(v4, [zero]);
        let h2: Tile<f32, { [2] }> = extract(v4, [one]);
        let v2 = l2 + h2;
        let l1: Tile<f32, { [1] }> = extract(v2, [zero]);
        let h1: Tile<f32, { [1] }> = extract(v2, [one]);
        let v1 = l1 + h1;

        let dst:PointerTile<*mut f32,{[1]}>=output_one.offset_tile(broadcast_scalar(row,shape![1]));
        store_ptr_tko(
            dst,
            v1,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            Latency::<0>,
        );
    }
}
fn main() {
    let out = std::env::args_os().nth(1).expect("bytecode output");
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(move || {
            let artifact = KernelCompiler::new(q8::__module_ast_self, "q8", "q8_2048")
                .target("sm_89")
                .compile()
                .expect("compile Q8 kernel");
            std::fs::write(out, artifact.bytecode().expect("serialize Q8")).unwrap();
        })
        .unwrap()
        .join()
        .unwrap();
}
