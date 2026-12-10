//! Gates for the row-streaming SALT V2 GEMV (`salt_v2_stream_f32`).
//!
//! The kernel reads a row's B3 plane-tiles as aligned 32-bit words and reduces by
//! shuffle, so it reassociates the K-sum: parity is a relative-error bound against
//! the CPU reference, never equality. Every comparison also pins the receipt,
//! because a fast entry point that quietly fell back to another kernel would pass
//! an error bound while measuring nothing about this one.
//!
//! The kernel serves only B3 at scale group 128 with a whole number of 256-wide
//! tiles, so these tensors are built to that shape. They cycle one, two and three
//! planes per tile, which is what makes the per-row plane-tile table non-trivial,
//! and one shape runs past 256 tiles so rows anchor on a stored rank prefix and
//! straddle it.
#![cfg(feature = "cuda")]

use half::f16;
use tritium_cpu::salt_v2::salt_v2_matvec;
use tritium_cuda::{CudaBackend, SaltV2ForwardMode};
use tritium_format::salt_v2::SaltV2Codec;
use tritium_format::salt_v2_package::{
    SaltV2Package, SaltV2Plane, SaltV2Tensor, SaltV2Tile, SaltV2Transform,
};

const SCALE_GROUP: usize = 128;

/// Deterministic trits with every value present and exactly one zero per four
/// (so the same tensor is also valid under S34).
fn trits_for(tile: usize, plane: usize) -> Vec<i8> {
    let zero_slot = (tile + plane) % 4;
    (0..256)
        .map(|index| {
            if index % 4 == zero_slot {
                0
            } else if (index * 7 + tile * 3 + plane) % 5 < 2 {
                1
            } else {
                -1
            }
        })
        .collect()
}

fn tensor(rows: usize, columns: usize, planes_of: impl Fn(usize) -> usize) -> SaltV2Tensor {
    let tiles = (0..rows * columns / 256)
        .map(|tile| {
            let planes = (0..planes_of(tile))
                .map(|plane| {
                    let scales = (0..256 / SCALE_GROUP)
                        .map(|group| {
                            let step = (tile * 5 + group * 3 + plane) % 17;
                            f16::from_f32(0.03125 + step as f32 / 64.0)
                        })
                        .collect();
                    SaltV2Plane::new_with_scale_group_size(
                        trits_for(tile, plane),
                        scales,
                        SCALE_GROUP,
                    )
                    .unwrap()
                })
                .collect();
            SaltV2Tile::new(planes).unwrap()
        })
        .collect();
    SaltV2Tensor::new_with_layout(
        "stream.weight",
        vec![rows as u64, columns as u64],
        SaltV2Transform::None,
        SCALE_GROUP,
        tiles,
    )
    .unwrap()
}

fn activation(batch: usize, columns: usize) -> Vec<f32> {
    (0..batch * columns)
        .map(|index| ((index as f32) * 0.37).sin() * 0.8 + ((index % 13) as f32 - 6.0) / 50.0)
        .collect()
}

fn check(
    cuda: &CudaBackend,
    tensor: &SaltV2Tensor,
    codec: SaltV2Codec,
    expect: SaltV2ForwardMode,
    label: &str,
) {
    let rows = tensor.dims()[0] as usize;
    let columns = tensor.dims()[1] as usize;
    let package = SaltV2Package::new(codec, vec![tensor.clone()]).unwrap();
    let resident = cuda.upload_salt_v2(tensor, codec).unwrap();
    for batch in [1usize, 3] {
        let act = activation(batch, columns);
        let mut expected = Vec::with_capacity(batch * rows);
        for row in 0..batch {
            let slice = &act[row * columns..(row + 1) * columns];
            expected.extend(salt_v2_matvec(&package, 0, slice).unwrap().output);
        }
        let fast = cuda.salt_v2_forward_fast(&resident, &act, batch).unwrap();
        assert_eq!(
            fast.receipt.mode(),
            expect,
            "{label} {codec:?} batch {batch}: wrong kernel answered"
        );
        let peak = expected
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()))
            .max(f32::MIN_POSITIVE);
        for (lane, (&got, &want)) in fast.output.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() / peak <= 1e-5,
                "{label} {codec:?} batch {batch} lane {lane}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn stream_kernel_matches_the_reference_on_ragged_planes() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping SALT V2 stream parity: no CUDA device");
        return;
    };
    let ragged = tensor(6, 1024, |tile| tile % 3 + 1);
    check(
        &cuda,
        &ragged,
        SaltV2Codec::B3,
        SaltV2ForwardMode::FastRowStream,
        "ragged",
    );
    let single = tensor(5, 512, |_| 1);
    check(
        &cuda,
        &single,
        SaltV2Codec::B3,
        SaltV2ForwardMode::FastRowStream,
        "single",
    );
}

#[test]
fn stream_kernel_matches_the_reference_across_a_rank_prefix_boundary() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping SALT V2 stream rank-prefix parity: no CUDA device");
        return;
    };
    // Three tiles per row does not divide the 256-tile rank stride, so rows past
    // tile 256 anchor on a stored prefix and straddle it mid-row. 120 x 768 is
    // 360 tiles.
    let crossing = tensor(120, 768, |tile| (tile * 7) % 3 + 1);
    check(
        &cuda,
        &crossing,
        SaltV2Codec::B3,
        SaltV2ForwardMode::FastRowStream,
        "crossing",
    );
}

#[test]
fn other_codecs_take_the_warp_kernel_and_say_so() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping SALT V2 stream eligibility: no CUDA device");
        return;
    };
    // The stream kernel is B3-only; D2 at the same shape must name the warp kernel.
    let ragged = tensor(6, 1024, |tile| tile % 3 + 1);
    check(
        &cuda,
        &ragged,
        SaltV2Codec::D2,
        SaltV2ForwardMode::FastWarpReduce,
        "d2",
    );
}

/// The A8 row-stream GEMV against an exact reference built from the same int8
/// activations and scales the kernel saw.
///
/// Quantization error is not the kernel's to answer for, so the reference uses
/// the device's own quantized activations, dequantized. What remains is only the
/// kernel's arithmetic: exact int32 partials, then a float fold per word.
#[test]
fn a8_kernel_matches_a_reference_on_its_own_quantized_inputs() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping SALT V2 A8 parity: no CUDA device");
        return;
    };
    for (label, tensor) in [
        ("ragged", tensor(6, 1024, |tile| tile % 3 + 1)),
        ("crossing", tensor(120, 768, |tile| (tile * 7) % 3 + 1)),
    ] {
        let rows = tensor.dims()[0] as usize;
        let columns = tensor.dims()[1] as usize;
        let package = SaltV2Package::new(SaltV2Codec::B3, vec![tensor.clone()]).unwrap();
        let resident = cuda.upload_salt_v2(&tensor, SaltV2Codec::B3).unwrap();
        let act = activation(1, columns);
        let (output, quantized, scale) = cuda.salt_v2_forward_a8_probe(&resident, &act, 1).unwrap();
        // The quantizer is itself checked: every value within half a step.
        for (index, (&q, &x)) in quantized.iter().zip(&act).enumerate() {
            let step = scale[index / 128];
            assert!(
                (f32::from(q) * step - x).abs() <= step * 0.5 + 1e-6,
                "{label}: activation {index} quantized to {q} at step {step}, from {x}"
            );
        }
        let dequantized: Vec<f32> = quantized
            .iter()
            .enumerate()
            .map(|(index, &q)| f32::from(q) * scale[index / 128])
            .collect();
        let expected = salt_v2_matvec(&package, 0, &dequantized).unwrap().output;
        assert_eq!(output.len(), rows);
        let peak = expected
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()))
            .max(f32::MIN_POSITIVE);
        for (lane, (&got, &want)) in output.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() / peak <= 1e-5,
                "{label} lane {lane}: A8 {got} vs reference on its own inputs {want}"
            );
        }
    }
}

/// The multi-row (prefill) row-stream GEMV against the per-row stream kernel:
/// every output bit-identical, for row counts inside one group of eight, at its
/// edge, and spanning several groups (grid.y).
#[test]
fn multi_row_stream_is_bit_identical_to_the_per_row_kernel() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping SALT V2 multi-row parity: no CUDA device");
        return;
    };
    for (label, tensor) in [
        ("ragged", tensor(8, 1024, |tile| tile % 3 + 1)),
        ("crossing", tensor(120, 768, |tile| (tile * 7) % 3 + 1)),
    ] {
        let columns = tensor.dims()[1] as usize;
        let resident = cuda.upload_salt_v2(&tensor, SaltV2Codec::B3).unwrap();
        for m in [1usize, 2, 3, 8, 9, 17] {
            let act = activation(m, columns);
            let reference = cuda.salt_v2_forward_fast(&resident, &act, m).unwrap();
            assert_eq!(
                reference.receipt.mode(),
                SaltV2ForwardMode::FastRowStream,
                "{label} m {m}: reference must be the row-stream kernel"
            );
            let rows = cuda.salt_v2_forward_rows_probe(&resident, &act, m).unwrap();
            assert_eq!(rows.len(), reference.output.len(), "{label} m {m}: length");
            for (index, (got, want)) in rows.iter().zip(&reference.output).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{label} m {m} output {index}: {got} vs {want}"
                );
            }
        }
    }
}

/// `got` equals `want` bit for bit (NaN payloads included).
fn assert_bit_identical(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}: output {index}: {g} vs {w}"
        );
    }
}

/// The tensor-core GEMM (`salt_v2_mma_rows*`) is fast tier under RFC 0001: every
/// output within 1e-4 of the row-stream kernel relative to its row's peak (it
/// carries ~22 significant bits per product, so the measured error is far
/// smaller), and batch-invariant within each kernel -- an activation row's outputs
/// are bit-identical whatever other rows share the launch, as long as the row
/// count stays on one side of the int8 (`m <= 16`) / f16 (`m > 16`) split, which
/// keeps a verification's rows independent of how many were drafted. Shapes
/// cover ragged planes, a rank-prefix crossing, several K-splits, and the int8,
/// 16- and 64-row kernels.
#[test]
fn tensor_core_gemm_is_within_the_fast_tier_and_batch_invariant() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping SALT V2 tensor-core parity: no CUDA device");
        return;
    };
    for (label, tensor) in [
        ("ragged", tensor(32, 1024, |tile| tile % 3 + 1)),
        ("crossing", tensor(128, 768, |tile| (tile * 7) % 3 + 1)),
        ("deep", tensor(16, 4096, |_| 3)),
    ] {
        let rows = tensor.dims()[0] as usize;
        let columns = tensor.dims()[1] as usize;
        let resident = cuda.upload_salt_v2(&tensor, SaltV2Codec::B3).unwrap();
        let full = activation(64, columns);
        let mut worst = 0.0f32;
        let mut first_rows = Vec::new();
        for m in [1usize, 5, 16, 17, 64] {
            let act = &full[..m * columns];
            let reference = cuda.salt_v2_forward_rows_probe(&resident, act, m).unwrap();
            let got = cuda.salt_v2_forward_mma_probe(&resident, act, m).unwrap();
            assert_eq!(got.len(), reference.len(), "{label} m {m}: length");
            if m <= 16 {
                let v2 = cuda
                    .salt_v2_forward_mma_imma2_probe(&resident, act, m)
                    .unwrap();
                assert_bit_identical(&v2, &got, &format!("{label} m {m}: imma2 vs int8"));
            }
            for (want, have) in reference.chunks(rows).zip(got.chunks(rows)) {
                let peak = want
                    .iter()
                    .fold(0.0f32, |peak, value| peak.max(value.abs()));
                for (&w, &h) in want.iter().zip(have) {
                    worst = worst.max((w - h).abs() / peak.max(f32::MIN_POSITIVE));
                }
            }
            first_rows.push(got[..rows].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        eprintln!("{label}: worst peak-relative error {worst:.3e}");
        assert!(
            worst <= 1e-4,
            "{label}: tensor-core error {worst:.3e} exceeds 1e-4"
        );
        // Cases 0..3 run the int8 kernel, 3.. the f16 ones.
        for (index, bits) in first_rows.iter().enumerate() {
            let base = if index < 3 { 0 } else { 3 };
            assert_eq!(
                bits, &first_rows[base],
                "{label}: row 0 changed with batch size (case {index})"
            );
        }
    }
}

/// `tensor`'s weights in f64, row-major: plane `p` of tile `row * tiles + t`
/// holds `trits_for(tile, p)` with one scale per 128 columns.
fn dense_f64(rows: usize, columns: usize, planes_of: impl Fn(usize) -> usize) -> Vec<f64> {
    let tiles = columns / 256;
    let mut weights = vec![0.0f64; rows * columns];
    for row in 0..rows {
        for t in 0..tiles {
            let tile = row * tiles + t;
            for plane in 0..planes_of(tile) {
                let trits = trits_for(tile, plane);
                for (index, &trit) in trits.iter().enumerate() {
                    let group = index / SCALE_GROUP;
                    let step = (tile * 5 + group * 3 + plane) % 17;
                    let scale = f64::from(f16::from_f32(0.03125 + step as f32 / 64.0).to_f32());
                    weights[row * columns + t * 256 + index] += scale * f64::from(trit);
                }
            }
        }
    }
    weights
}

/// Activations with a wide spread inside each 128-column group: mostly O(1),
/// some near zero, and one outlier of about 100 per group.
fn spiky_activation(batch: usize, columns: usize) -> Vec<f32> {
    (0..batch * columns)
        .map(|index| {
            let base = ((index as f32) * 0.37).sin() * 0.8;
            match index % 128 {
                17 => base * 120.0 + 3.0,
                40..=47 => base * 1e-4,
                _ => base + ((index % 13) as f32 - 6.0) / 50.0,
            }
        })
        .collect()
}

/// The int8 tensor-core GEMM (`salt_v2_imma_rows16_f32`, every `m <= 16` by
/// default) against an f64 reference, for every m from 1 to 16 over ragged,
/// three-plane, rank-crossing, multi-split and unsplit shapes, on smooth and on spiky
/// activations. Its error is reported next to the f16 kernel's on the same
/// inputs; it must stay within the fast tier's 1e-5 of each row's peak (the f16
/// kernel is held to 1e-4 against the GEMV), and an activation row's outputs
/// must not depend on how many rows share the launch. Its v2
/// (`TRITIUM_SALT_MMA_SMALL=imma2`) must match it bit for bit at every m.
#[test]
fn int8_tensor_core_gemm_matches_an_f64_reference_for_every_small_m() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping SALT V2 int8 tensor-core parity: no CUDA device");
        return;
    };
    type Planes = fn(usize) -> usize;
    let shapes: [(&str, usize, usize, Planes); 6] = [
        ("ragged", 32, 1024, |tile| tile % 3 + 1),
        ("crossing", 128, 768, |tile| (tile * 7) % 3 + 1),
        ("deep", 16, 4096, |_| 3),
        ("single", 48, 2560, |_| 1),
        // Few row blocks over a long K: the launch splits K (see salt_v2_mma_splits).
        ("split", 16, 17408, |tile| tile % 2 + 1),
        // One tile: a single K-split, so the GEMM writes the outputs itself
        // instead of through the reduce (as the language head does).
        ("one-tile", 32, 256, |tile| tile % 3 + 1),
    ];
    for (label, rows, columns, planes) in shapes {
        let host = tensor(rows, columns, planes);
        let weights = dense_f64(rows, columns, planes);
        let resident = cuda.upload_salt_v2(&host, SaltV2Codec::B3).unwrap();
        for (kind, full) in [
            ("smooth", activation(16, columns)),
            ("spiky", spiky_activation(16, columns)),
        ] {
            let (mut int8_worst, mut f16_worst, mut gap_worst) = (0.0f64, 0.0f64, 0.0f64);
            let mut first_row: Option<Vec<u32>> = None;
            for m in 1..=16usize {
                let act = &full[..m * columns];
                let int8 = cuda.salt_v2_forward_mma_probe(&resident, act, m).unwrap();
                let v2 = cuda
                    .salt_v2_forward_mma_imma2_probe(&resident, act, m)
                    .unwrap();
                assert_bit_identical(&v2, &int8, &format!("{label} {kind} m {m}: imma2 vs int8"));
                let f16 = cuda
                    .salt_v2_forward_mma_f16_probe(&resident, act, m)
                    .unwrap();
                for a in 0..m {
                    let x = &act[a * columns..(a + 1) * columns];
                    let reference: Vec<f64> = (0..rows)
                        .map(|r| {
                            weights[r * columns..(r + 1) * columns]
                                .iter()
                                .zip(x)
                                .map(|(w, &v)| w * f64::from(v))
                                .sum()
                        })
                        .collect();
                    let peak = reference.iter().fold(0.0f64, |p, v| p.max(v.abs()));
                    for r in 0..rows {
                        let want = reference[r];
                        let got = f64::from(int8[a * rows + r]);
                        let other = f64::from(f16[a * rows + r]);
                        int8_worst = int8_worst.max((got - want).abs() / peak);
                        f16_worst = f16_worst.max((other - want).abs() / peak);
                        gap_worst = gap_worst.max((got - other).abs() / peak);
                    }
                }
                let bits: Vec<u32> = int8[..rows].iter().map(|v| v.to_bits()).collect();
                match &first_row {
                    None => first_row = Some(bits),
                    Some(first) => {
                        assert_eq!(&bits, first, "{label} {kind}: row 0 changed with m = {m}")
                    }
                }
            }
            eprintln!(
                "{label:8} {kind:6}: peak-relative error vs f64: int8 {int8_worst:.2e}, \
                 f16 {f16_worst:.2e}; int8 vs f16 {gap_worst:.2e}"
            );
            assert!(
                int8_worst <= 1e-5,
                "{label} {kind}: int8 tensor-core error {int8_worst:.3e} exceeds 1e-5"
            );
        }
    }
}

/// A non-finite activation must reach the outputs it feeds, not vanish in the
/// int8 quantization.
#[test]
fn int8_tensor_core_gemm_propagates_non_finite_activations() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping SALT V2 int8 tensor-core NaN check: no CUDA device");
        return;
    };
    let host = tensor(16, 512, |_| 1);
    let resident = cuda.upload_salt_v2(&host, SaltV2Codec::B3).unwrap();
    let mut act = activation(3, 512);
    act[512 + 300] = f32::NAN;
    act[2 * 512 + 7] = f32::INFINITY;
    let int8 = cuda.salt_v2_forward_mma_probe(&resident, &act, 3).unwrap();
    let v2 = cuda
        .salt_v2_forward_mma_imma2_probe(&resident, &act, 3)
        .unwrap();
    assert_bit_identical(&v2, &int8, "non-finite: imma2 vs int8");
    for (kernel, out) in [("int8", &int8), ("imma2", &v2)] {
        assert!(
            out[..16].iter().all(|v| v.is_finite()),
            "{kernel}: row 0 is clean"
        );
        assert!(
            out[16..32].iter().all(|v| v.is_nan()),
            "{kernel}: row 1 carries its NaN"
        );
        assert!(
            out[32..].iter().all(|v| !v.is_finite()),
            "{kernel}: row 2 carries its infinity"
        );
    }
}

/// A/B timing of the small-m tensor-core kernels at Bonsai 2's projection
/// shapes: the int8 kernel (v1, the default), its v2
/// (`TRITIUM_SALT_MMA_SMALL=imma2`) and the f16 kernel, for m in {1, 2, 4, 8,
/// 16}, on single-plane weights (Bonsai 2) and on 1.28 planes per tile (the
/// Qwen3.6 bundle's mean). A timed launch is one whole projection: the
/// activation split where the kernel has one, the GEMM and the K-split reduce.
///
/// A verification streams every layer's weights from DRAM once, so each case
/// rotates through enough resident copies of its weights (at least
/// `TRITIUM_IMMA2_BENCH_STREAM_MB`, default 192 MB, against the RTX 4090's 72 MB
/// L2) that no launch finds them in L2. `TRITIUM_IMMA2_BENCH_STREAM_MB=1` keeps
/// one copy: the L2-resident figure. Each repeat runs the three kernels in a
/// rotated order, so clock or thermal drift over a case does not favour one.
/// Reports the minimum and median over repeats of the mean microseconds per
/// launch, and checks v2 against v1 bit for bit on every case. Run it alone on
/// an otherwise idle GPU (`research/evidence/bonsai-imma-v2/README.md`):
///
/// ```text
/// cargo test --release --locked -p tritium-cuda --features cuda --test salt_v2_stream \
///     -- --ignored --nocapture --exact imma2_ab_bench_at_bonsai_shapes
/// ```
///
/// `TRITIUM_IMMA2_BENCH_LAUNCHES` (default 200) and `TRITIUM_IMMA2_BENCH_REPEATS`
/// (default 7) set the launches per timing and the repeats.
#[test]
#[ignore = "GPU timing probe (a few minutes); run on an idle GPU"]
fn imma2_ab_bench_at_bonsai_shapes() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping the imma2 A/B bench: no CUDA device");
        return;
    };
    let setting = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value > 0)
            .unwrap_or(default)
    };
    let launches = setting("TRITIUM_IMMA2_BENCH_LAUNCHES", 200);
    let repeats = setting("TRITIUM_IMMA2_BENCH_REPEATS", 7);
    let stream_bytes = setting("TRITIUM_IMMA2_BENCH_STREAM_MB", 192) as f64 * 1e6;
    // Bonsai 2 (27B): fused DeltaNet qkv|z|b|a, DeltaNet out, fused MLP gate|up,
    // MLP down, fused attention q|k|v.
    let shapes: [(&str, usize, usize); 5] = [
        ("dn-in", 16384, 5120),
        ("dn-out", 5120, 6144),
        ("gate+up", 34816, 5120),
        ("down", 5120, 17408),
        ("attn-in", 14336, 5120),
    ];
    let single: fn(usize) -> usize = |_| 1;
    // 9 of every 32 tiles carry a second plane: 1.28 planes per tile.
    let mixed: fn(usize) -> usize = |tile| if tile % 32 < 9 { 2 } else { 1 };
    let kernels = ["int8", "imma2", "f16"];
    eprintln!(
        "launches per timing {launches}, repeats {repeats}, weights streamed over at least \
         {:.0} MB; us per projection, min / median",
        stream_bytes / 1e6
    );
    for (planes_label, planes) in [("1.00 planes", single), ("1.28 planes", mixed)] {
        for (label, rows, columns) in shapes {
            let host = tensor(rows, columns, planes);
            let plane_tiles: usize = (0..rows * columns / 256).map(planes).sum();
            // B3 payload (52 bytes) and two f16 scales per plane-tile.
            let weight_bytes = plane_tiles as f64 * 56.0;
            let copies: Vec<_> = (0..(stream_bytes / weight_bytes).ceil().max(1.0) as usize)
                .map(|_| cuda.upload_salt_v2(&host, SaltV2Codec::B3).unwrap())
                .collect();
            drop(host);
            let full = activation(16, columns);
            for m in [1usize, 2, 4, 8, 16] {
                let act = &full[..m * columns];
                let mut times: Vec<Vec<f64>> = vec![Vec::with_capacity(repeats); kernels.len()];
                let mut outputs: Vec<Vec<f32>> = vec![Vec::new(); kernels.len()];
                for repeat in 0..repeats {
                    for turn in 0..kernels.len() {
                        let index = (repeat + turn) % kernels.len();
                        let (got, micros) = cuda
                            .salt_v2_mma_timing_probe(&copies, act, m, kernels[index], launches)
                            .unwrap();
                        times[index].push(micros);
                        outputs[index] = got;
                    }
                }
                let mut line = format!(
                    "{label:8} {rows:5}x{columns:<5} {planes_label} x{} m={m:2}:",
                    copies.len()
                );
                let mut medians = Vec::new();
                for (kernel, samples) in kernels.iter().zip(&mut times) {
                    samples.sort_by(f64::total_cmp);
                    let (min, median) = (samples[0], samples[samples.len() / 2]);
                    line.push_str(&format!(
                        "  {kernel} {min:6.1} / {median:6.1} ({:4.0} GB/s)",
                        weight_bytes / (min * 1e3)
                    ));
                    medians.push(median);
                }
                line.push_str(&format!(
                    "  imma2 speedup {:.2}x (medians)",
                    medians[0] / medians[1]
                ));
                eprintln!("{line}");
                assert_bit_identical(
                    &outputs[1],
                    &outputs[0],
                    &format!("{label} {planes_label} m {m}: imma2 vs int8"),
                );
            }
        }
    }
}
