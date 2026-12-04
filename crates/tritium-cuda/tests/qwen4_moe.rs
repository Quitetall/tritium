//! Gates for the Qwen4 MoE device kernels.
//!
//! - `salt_v2_stream_f32_experts` (grouped expert GEMV over a stacked tensor) must
//!   be bit-identical, slot by slot, to the single-tensor row-stream kernel run on
//!   that expert alone -- the stacked layout may move where a row sits, never how
//!   it is summed.
//! - `q4_router_topk` must pick exactly the host f64 reference's experts, ties to
//!   the lower index, and its weights must match to f32 rounding.
//! - `q4_expert_swiglu` and `q4_moe_combine` against host references.
//!
//! All tensors are synthetic and small (well under a megabyte of device memory).
#![cfg(feature = "cuda")]

use half::f16;
use tritium_cuda::{CudaBackend, SaltV2ForwardMode};
use tritium_format::salt_v2::SaltV2Codec;
use tritium_format::salt_v2_package::{SaltV2Plane, SaltV2Tensor, SaltV2Tile, SaltV2Transform};

const SCALE_GROUP: usize = 128;
const TILE: usize = 256;

/// Deterministic trits for one tile of one expert's row, distinct per expert.
fn trits_for(seed: usize, plane: usize) -> Vec<i8> {
    (0..TILE)
        .map(|index| match (index * 7 + seed * 13 + plane * 5) % 9 {
            0..=2 => 1,
            3..=5 => -1,
            _ => 0,
        })
        .collect()
}

/// Tile `tile` of row `row` of expert `expert`, with `planes` planes.
fn expert_tile(expert: usize, row: usize, tile: usize, planes: usize) -> SaltV2Tile {
    let seed = expert * 1_000_003 + row * 31 + tile;
    let planes = (0..planes)
        .map(|plane| {
            let scales = (0..TILE / SCALE_GROUP)
                .map(|group| {
                    let step = (seed * 5 + group * 3 + plane) % 17;
                    f16::from_f32(0.03125 + step as f32 / 64.0)
                })
                .collect();
            SaltV2Plane::new_with_scale_group_size(trits_for(seed, plane), scales, SCALE_GROUP)
                .unwrap()
        })
        .collect();
    SaltV2Tile::new(planes).unwrap()
}

/// Experts `experts` stacked in order into one `[len * rows, columns]` tensor.
fn stacked(
    experts: &[usize],
    rows: usize,
    columns: usize,
    planes_of: &dyn Fn(usize, usize, usize) -> usize,
) -> SaltV2Tensor {
    let tiles_per_row = columns / TILE;
    let mut tiles = Vec::new();
    for &expert in experts {
        for row in 0..rows {
            for tile in 0..tiles_per_row {
                tiles.push(expert_tile(expert, row, tile, planes_of(expert, row, tile)));
            }
        }
    }
    SaltV2Tensor::new_with_layout(
        "experts.weight",
        vec![(experts.len() * rows) as u64, columns as u64],
        SaltV2Transform::None,
        SCALE_GROUP,
        tiles,
    )
    .unwrap()
}

fn activation(len: usize, phase: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let x = (index + phase * 977) as f32;
            (x * 0.37).sin() * 0.8 + ((index % 13) as f32 - 6.0) / 50.0
        })
        .collect()
}

/// The single-tensor row-stream kernel on one expert alone, for one input.
fn expert_alone(
    cuda: &CudaBackend,
    expert: usize,
    rows: usize,
    columns: usize,
    planes_of: &dyn Fn(usize, usize, usize) -> usize,
    input: &[f32],
) -> Vec<f32> {
    let tensor = stacked(&[expert], rows, columns, planes_of);
    let resident = cuda.upload_salt_v2(&tensor, SaltV2Codec::B3).unwrap();
    let forward = cuda.salt_v2_forward_fast(&resident, input, 1).unwrap();
    assert_eq!(
        forward.receipt.mode(),
        SaltV2ForwardMode::FastRowStream,
        "the reference must be salt_v2_stream_f32"
    );
    forward.output
}

fn assert_bits(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label} output {index}: {g:e} vs {w:e}"
        );
    }
}

const EXPERTS: usize = 16;

fn single_plane(_: usize, _: usize, _: usize) -> usize {
    1
}

fn ragged_planes(expert: usize, row: usize, tile: usize) -> usize {
    (expert + row * 3 + tile) % 3 + 1
}

/// Gate one grouped launch slot by slot against the expert-alone kernel.
#[allow(clippy::too_many_arguments)]
fn check_grouped(
    cuda: &CudaBackend,
    rows: usize,
    columns: usize,
    planes_of: &dyn Fn(usize, usize, usize) -> usize,
    ids: &[u32],
    slot_group: usize,
    stride: usize,
    label: &str,
) {
    let all: Vec<usize> = (0..EXPERTS).collect();
    let tensor = stacked(&all, rows, columns, planes_of);
    let resident = cuda.upload_salt_v2(&tensor, SaltV2Codec::B3).unwrap();
    let inputs = (ids.len() - 1) / slot_group + 1;
    let act = activation(inputs * columns.max(stride), rows + columns);
    let output = cuda
        .qwen4_experts_stream(&resident, rows, ids, slot_group, stride, &act)
        .unwrap();
    assert_eq!(output.len(), ids.len() * rows, "{label}: output length");

    // The same rows streamed by the single-tensor kernel over the whole stack.
    let mut whole_cache: Vec<Option<Vec<f32>>> = vec![None; inputs];
    for (slot, &expert) in ids.iter().enumerate() {
        let start = (slot / slot_group) * stride;
        let input = &act[start..start + columns];
        let want = expert_alone(cuda, expert as usize, rows, columns, planes_of, input);
        let got = &output[slot * rows..(slot + 1) * rows];
        assert_bits(got, &want, &format!("{label} slot {slot} expert {expert}"));

        let whole = whole_cache[slot / slot_group].get_or_insert_with(|| {
            cuda.salt_v2_forward_fast(&resident, input, 1)
                .unwrap()
                .output
        });
        let base = expert as usize * rows;
        assert_bits(
            got,
            &whole[base..base + rows],
            &format!("{label} slot {slot} expert {expert} (in the stack)"),
        );
    }
}

/// Unsorted, as the router emits them (rank order, not expert order).
const DECODE_IDS: [u32; 8] = [13, 2, 7, 0, 15, 9, 4, 11];

#[test]
fn grouped_experts_match_the_single_kernel_bit_for_bit() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 grouped expert parity: no CUDA device");
        return;
    };
    for rows in [64usize, 128] {
        for columns in [256usize, 512] {
            for (planes_name, planes_of) in [
                (
                    "single",
                    &single_plane as &dyn Fn(usize, usize, usize) -> usize,
                ),
                ("ragged", &ragged_planes),
            ] {
                let label = format!("{planes_name} {rows}x{columns}");
                // gate_up at decode: every slot reads the one token.
                check_grouped(
                    &cuda,
                    rows,
                    columns,
                    planes_of,
                    &DECODE_IDS,
                    DECODE_IDS.len(),
                    0,
                    &format!("{label} shared input"),
                );
                // down: each slot reads its own input row.
                check_grouped(
                    &cuda,
                    rows,
                    columns,
                    planes_of,
                    &DECODE_IDS,
                    1,
                    columns,
                    &format!("{label} per-slot input"),
                );
            }
        }
    }
}

#[test]
fn grouped_experts_serve_several_tokens_and_repeated_experts() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 grouped expert prefill parity: no CUDA device");
        return;
    };
    // Two tokens of eight slots; expert 7 is chosen by both, expert 3 twice in one
    // (the kernel does not require distinct ids).
    let ids = [13u32, 2, 7, 0, 15, 9, 4, 11, 7, 3, 3, 14, 1, 5, 8, 6];
    check_grouped(&cuda, 64, 512, &ragged_planes, &ids, 8, 512, "two tokens");
}

#[test]
fn an_out_of_range_expert_poisons_only_its_slot() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 grouped expert bounds check: no CUDA device");
        return;
    };
    let rows = 64;
    let columns = 256;
    let all: Vec<usize> = (0..EXPERTS).collect();
    let tensor = stacked(&all, rows, columns, &single_plane);
    let resident = cuda.upload_salt_v2(&tensor, SaltV2Codec::B3).unwrap();
    let act = activation(columns, 1);
    let ids = [3u32, EXPERTS as u32, 5];
    let output = cuda
        .qwen4_experts_stream(&resident, rows, &ids, 3, 0, &act)
        .unwrap();
    assert!(output[rows..2 * rows].iter().all(|value| value.is_nan()));
    assert!(output[..rows].iter().all(|value| value.is_finite()));
    assert!(output[2 * rows..].iter().all(|value| value.is_finite()));
    // Rows that are not a whole number of experts are refused up front.
    assert!(
        cuda.qwen4_experts_stream(&resident, 100, &ids, 3, 0, &act)
            .is_err()
    );
}

// ---------------------------------------------------------------- router

/// Host f64 reference: softmax over every expert, top-k by probability (ties to
/// the lower index), renormalised over the selected k.
fn router_reference(logits: &[f32], top_k: usize) -> (Vec<u32>, Vec<f64>) {
    let max = logits
        .iter()
        .fold(f64::NEG_INFINITY, |m, &l| m.max(f64::from(l)));
    let exps: Vec<f64> = logits.iter().map(|&l| (f64::from(l) - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    // Exact softmax is strictly monotonic in the logit, so rank by logit.
    order.sort_by(|&a, &b| {
        f64::from(logits[b])
            .partial_cmp(&f64::from(logits[a]))
            .unwrap()
            .then(a.cmp(&b))
    });
    order.truncate(top_k);
    let probs: Vec<f64> = order.iter().map(|&e| exps[e] / total).collect();
    let selected: f64 = probs.iter().sum();
    (
        order.iter().map(|&e| e as u32).collect(),
        probs.iter().map(|p| p / selected).collect(),
    )
}

struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn check_router(cuda: &CudaBackend, logits: &[f32], experts: usize, top_k: usize, label: &str) {
    let (ids, weights) = cuda.qwen4_router_topk(logits, experts, top_k).unwrap();
    let m = logits.len() / experts;
    assert_eq!(ids.len(), m * top_k);
    for row in 0..m {
        let (want_ids, want_weights) =
            router_reference(&logits[row * experts..(row + 1) * experts], top_k);
        let got_ids = &ids[row * top_k..(row + 1) * top_k];
        assert_eq!(got_ids, &want_ids[..], "{label} row {row}: expert ids");
        let mut sum = 0.0f64;
        for (rank, (&got, &want)) in weights[row * top_k..(row + 1) * top_k]
            .iter()
            .zip(&want_weights)
            .enumerate()
        {
            sum += f64::from(got);
            assert!(
                (f64::from(got) - want).abs() <= 4e-7 * want.max(1e-3),
                "{label} row {row} rank {rank}: weight {got} vs {want}"
            );
        }
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "{label} row {row}: weights sum {sum}"
        );
    }
}

#[test]
fn router_matches_the_host_reference_on_random_logits() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 router parity: no CUDA device");
        return;
    };
    let mut rng = Lcg(0x5eed);
    // Decode (one row) and a batched prefill/verify shape that leaves the last
    // block partly empty.
    for (m, scale) in [(1usize, 4.0f32), (37, 8.0)] {
        let logits: Vec<f32> = (0..m * 256).map(|_| rng.next_f32() * scale).collect();
        check_router(&cuda, &logits, 256, 8, &format!("random m={m}"));
    }
    // Other shapes the kernel accepts: fewer experts than lanes, more than 256.
    let small: Vec<f32> = (0..3 * 20).map(|_| rng.next_f32() * 3.0).collect();
    check_router(&cuda, &small, 20, 4, "20 experts");
    let large: Vec<f32> = (0..2 * 512).map(|_| rng.next_f32() * 3.0).collect();
    check_router(&cuda, &large, 512, 32, "512 experts top-32");
}

#[test]
fn router_breaks_ties_to_the_lower_index_and_resolves_near_ties() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 router tie parity: no CUDA device");
        return;
    };
    let mut rows: Vec<Vec<f32>> = Vec::new();

    // Exact ties straddling the rank-8 boundary: experts 200, 5, 77 and 130 share
    // the 7th-best logit, so the lower two (5 and 77) must be selected.
    let mut exact = vec![-1.0f32; 256];
    for (rank, expert) in [250usize, 3, 90, 41, 180, 12].into_iter().enumerate() {
        exact[expert] = 3.0 - rank as f32 * 0.25;
    }
    for expert in [200usize, 5, 77, 130] {
        exact[expert] = 1.0;
    }
    rows.push(exact);

    // Near ties: neighbours one ulp apart, in both index orders, around the
    // boundary. Their fp32 probabilities may round equal; the logit order rules.
    let mut near = vec![-2.0f32; 256];
    let base = 0.75f32;
    let up = f32::from_bits(base.to_bits() + 1);
    let down = f32::from_bits(base.to_bits() - 1);
    for (expert, value) in [
        (10usize, up),
        (11, base),
        (12, down),
        (40, base),
        (41, up),
        (100, down),
        (101, base),
        (255, up),
        (0, down),
        (128, base),
    ] {
        near[expert] = value;
    }
    rows.push(near);

    // All equal: the first eight experts.
    rows.push(vec![0.5f32; 256]);

    // Signed zeros tie numerically.
    let mut zeros = vec![-3.0f32; 256];
    for (expert, value) in [(9usize, -0.0f32), (4, 0.0), (60, -0.0), (2, 0.0)] {
        zeros[expert] = value;
    }
    for expert in [30usize, 31, 32, 33] {
        zeros[expert] = 1.0;
    }
    rows.push(zeros);

    let logits: Vec<f32> = rows.concat();
    check_router(&cuda, &logits, 256, 8, "ties");

    let (ids, _) = cuda.qwen4_router_topk(&logits, 256, 8).unwrap();
    assert_eq!(&ids[0..8], &[250, 3, 90, 41, 180, 12, 5, 77]);
    assert_eq!(&ids[16..24], &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(&ids[24..32], &[30, 31, 32, 33, 2, 4, 9, 60]);
}

#[test]
fn router_rejects_shapes_past_its_limits() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 router limits: no CUDA device");
        return;
    };
    assert!(cuda.qwen4_router_topk(&[0.0; 1024], 1024, 8).is_err());
    assert!(cuda.qwen4_router_topk(&[0.0; 256], 256, 33).is_err());
    assert!(cuda.qwen4_router_topk(&[0.0; 4], 4, 8).is_err());
}

// ---------------------------------------------------------------- glue

#[test]
fn expert_swiglu_matches_the_host() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 expert SwiGLU parity: no CUDA device");
        return;
    };
    let intermediate = 512;
    let slots = 8;
    let gate_up = activation(slots * 2 * intermediate, 7)
        .into_iter()
        .map(|value| value * 6.0)
        .collect::<Vec<_>>();
    let output = cuda.qwen4_expert_swiglu(&gate_up, intermediate).unwrap();
    for slot in 0..slots {
        for column in 0..intermediate {
            let gate = f64::from(gate_up[slot * 2 * intermediate + column]);
            let up = f64::from(gate_up[slot * 2 * intermediate + intermediate + column]);
            let want = gate / (1.0 + (-gate).exp()) * up;
            let got = f64::from(output[slot * intermediate + column]);
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1e-3),
                "slot {slot} column {column}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn moe_combine_matches_the_host() {
    let Ok(cuda) = CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 MoE combine parity: no CUDA device");
        return;
    };
    let (m, top_k, hidden) = (3usize, 8usize, 2048usize);
    let expert_out = activation(m * top_k * hidden, 3);
    let weights: Vec<f32> = (0..m * top_k)
        .map(|index| 0.05 + (index % top_k) as f32 * 0.02)
        .collect();
    let shared_gate = [-1.5f32, 0.0, 2.25];
    let shared_out = activation(m * hidden, 11);
    let output = cuda
        .qwen4_moe_combine(
            &expert_out,
            &weights,
            &shared_gate,
            &shared_out,
            top_k,
            hidden,
        )
        .unwrap();
    for token in 0..m {
        // The routed sum in the kernel's order with the kernel's f32 roundings
        // (separate multiply and add: it is built `--fmad=false`); only the
        // sigmoid's `expf` differs from the host, so the bound is a few ulps.
        let gate = 1.0 / (1.0 + (-f64::from(shared_gate[token])).exp());
        for column in 0..hidden {
            let mut routed = 0.0f32;
            for rank in 0..top_k {
                let product = weights[token * top_k + rank]
                    * expert_out[(token * top_k + rank) * hidden + column];
                routed += product;
            }
            let want = f64::from(routed) + gate * f64::from(shared_out[token * hidden + column]);
            let got = f64::from(output[token * hidden + column]);
            assert!(
                (got - want).abs() <= 2e-7 * want.abs().max(1.0),
                "token {token} column {column}: {got} vs {want}"
            );
        }
    }
}
