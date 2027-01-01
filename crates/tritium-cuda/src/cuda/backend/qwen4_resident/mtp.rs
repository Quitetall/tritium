//! One-layer Qwen4 MTP on the target stream. Uses the target's prefill
//! scratch only between target calls. A causal prefix needs only K/V for
//! earlier rows; attention, MoE and the head are evaluated for the last row.
use super::*;
use Arg::{F32 as F, I32 as I, Ptr as P, U32 as U};
use std::collections::HashMap;

type Addr = sys::CUdeviceptr;
type Result<T> = std::result::Result<T, BackendError>;
const H: usize = 2048;
const CH: usize = 8192;

const R: usize = 256;
const N: usize = 256;

pub(super) struct Draft {
    graphs: HashMap<(usize, bool), SendGraph>,
    _weights: Vec<CudaSlice<u8>>,
    _embedding: CudaSlice<u16>,
    _norms: Vec<CudaSlice<f32>>,
    _keys: CudaSlice<f32>,
    _values: CudaSlice<f32>,
    _functions: Vec<CudaFunction>,
    ptr: HashMap<String, Addr>,
    fun: HashMap<&'static str, sys::CUfunction>,
    ctrl: CudaSlice<i32>,
    packed: bool,
    pub(super) position: usize,
    window: usize,
    capacity: usize,
}

impl Draft {
    fn new(
        target: &Qwen4Resident,
        device: &CudaBackend,
        embedding: &[u16],
        packed: bool,
        mut read: impl FnMut(&str, &str, &[usize]) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let stream = &target.stream;
        if !target.draft_profile
            || target.verification.is_none()
            || target.position != 0
            || !Arc::ptr_eq(stream, &device.stream)
            || embedding.len() != 248320 * H
        {
            return Err(invalid(
                "native MTP requires the same CUDA backend and fresh admitted Qwen4-35B-A3B verifier",
            ));
        }
        let window = match std::env::var("TRITIUM_QWEN4_MTP_WINDOW") {
            Ok(s) => s
                .parse::<usize>()
                .ok()
                .filter(|n| (256..=8192).contains(n) && *n <= target.max_context)
                .ok_or_else(|| invalid("invalid MTP attention window"))?,
            Err(std::env::VarError::NotPresent) => target.max_context,
            _ => return Err(invalid("invalid MTP window")),
        };
        if window > 8192 {
            return Err(invalid("MTP above 8192 requires a bounded draft window"));
        }
        let mut ptr = HashMap::new();
        let mut weights = Vec::new();
        let mut norms = Vec::new();
        let mut add = |key: &str,
                       ty: &str,
                       shape: &[usize],
                       norm: bool,
                       extra: Option<(&str, &[usize])>|
         -> Result<()> {
            let checked = |data: Vec<u8>, dims: &[usize]| -> Result<Vec<u8>> {
                let elements: usize = dims.iter().product();
                if data.len() != elements * if ty == "U8" { 1 } else { 2 } {
                    return Err(invalid("invalid MTP byte count"));
                }
                if ty == "U8" {
                    if data.iter().any(|x| x & (x >> 1) & 0x55 != 0) {
                        return Err(invalid("reserved MTP D2 code"));
                    }
                } else {
                    let mask = if ty == "BF16" { 0x7f80 } else { 0x7c00 };
                    if data
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .any(|b| u16::from_le_bytes(*b) & mask == mask)
                    {
                        return Err(invalid("non-finite MTP parameter"));
                    }
                }
                Ok(data)
            };
            let mut data = checked(read(key, ty, shape)?, shape)?;
            if let Some((name, shape)) = extra {
                data.extend(checked(read(name, ty, shape)?, shape)?);
            }
            let address = if norm {
                let values: Vec<f32> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
                    .collect();
                let buf = stream
                    .clone_htod(&values)
                    .map_err(|e| driver_err("draft norm", &e))?;
                let a = dptr(&buf, stream);
                norms.push(buf);
                a
            } else {
                let buf = stream
                    .clone_htod(&data)
                    .map_err(|e| driver_err("draft weight", &e))?;
                let a = dptr(&buf, stream);
                weights.push(buf);
                a
            };
            ptr.insert(key.to_string(), address);
            Ok(())
        };
        for (key, width) in [
            ("pre_fc_norm_hidden.weight", CH),
            ("pre_fc_norm_embedding.weight", H),
            ("layers.0.self_attn.q_norm.weight", 256),
            ("layers.0.self_attn.k_norm.weight", 256),
        ] {
            add(key, "BF16", &[width], true, None)?;
        }
        for key in [
            "layers.0.attn_hyper_connection",
            "layers.0.mlp_hyper_connection",
            "hyper_connection_mixer",
        ] {
            add(&format!("{key}.hc_norm.weight"), "BF16", &[CH], true, None)?;
            let inject = format!("{key}.block_inject_weight.weight");
            let dims = [4, CH];
            add(
                &format!("{key}.input_mix_weight_down.weight"),
                "BF16",
                &[R, CH],
                false,
                (key != "hyper_connection_mixer").then_some((inject.as_str(), dims.as_slice())),
            )?;
            add(
                &format!("{key}.input_mix_weight_up.weight"),
                "BF16",
                &[CH, R],
                false,
                None,
            )?;
        }
        for (key, rows, cols) in [
            ("fc_embedding.weight", H, H),
            ("fc_hidden.weight", H, H),
            ("layers.0.self_attn.q_proj.weight", 8192, H),
            ("layers.0.self_attn.k_proj.weight", 512, H),
            ("layers.0.self_attn.v_proj.weight", 512, H),
            ("layers.0.self_attn.o_proj.weight", H, 4096),
            ("layers.0.mlp.shared_expert.down_proj.weight", H, 512),
        ] {
            add(key, "BF16", &[rows, cols], false, None)?;
        }
        add(
            "layers.0.mlp.gate.weight",
            "BF16",
            &[256, H],
            false,
            Some(("layers.0.mlp.shared_expert_gate.weight", &[1, H])),
        )?;
        add(
            "layers.0.mlp.shared_expert.gate_proj.weight",
            "BF16",
            &[512, H],
            false,
            Some(("layers.0.mlp.shared_expert.up_proj.weight", &[512, H])),
        )?;
        for (key, m, k) in [
            ("layers.0.mlp.experts.gate_up_proj", 1024, H),
            ("layers.0.mlp.experts.down_proj", H, 512),
        ] {
            if packed {
                add(&format!("{key}.d2"), "U8", &[256, 2, m, k / 4], false, None)?;
                add(
                    &format!("{key}.scale"),
                    "F16",
                    &[256, 2, m, k / 128],
                    false,
                    None,
                )?;
            } else {
                add(key, "BF16", &[256, m, k], false, None)?;
            }
        }
        let mut fun = HashMap::new();
        let mut functions = Vec::new();
        // All draft and shared primitives are in the same Rust overlay.
        // The retained CudaFunction handles own the module.
        for name in [
            "q4m_norm",
            "q4m_add",
            "q4m_experts",
            "q4r_hc_prep_rows",
            "q4r_hc_dots_rows",
            "q4r_hc_combine_rows",
            "q4r_hc_up_combine_rows",
            "q4r_gemv_bf16_warp_rows",
            "q4r_gemv_bf16_warp",
            "q4r_hc_down",
            "q4r_hc_up",
            "q4r_moe_combine",
            "q35_attn_prep_rows",
            "q35_attention",
            "q35_sigmoid_mul",
            "q4_router_topk",
            "q4_expert_swiglu",
        ] {
            let f = target
                ._kernels
                .oxide
                .load_function(name)
                .map_err(|e| driver_err("draft kernel", &e))?;
            fun.insert(name, f.cu_function());
            functions.push(f);
        }
        // At most two provisional rows are written beyond the committed
        // cursor at depth three. Reserve three so a rewind never aliases
        // a still-visible key, including at a wrap boundary.
        let capacity = target.max_context;
        #[cfg(feature = "qsa-half")]
        let capacity = if window + 3 < target.max_context
            && std::env::var("TRITIUM_QWEN4_MTP_RING").as_deref() == Ok("1")
        {
            let module = stream
                .context()
                .load_module(Ptx::from_src(include_str!(concat!(
                    env!("OUT_DIR"),
                    "/qsa_half.ptx"
                ))))
                .map_err(|e| driver_err("load draft ring", &e))?;
            for (slot, name) in [
                ("q35_attention", "draft_attention"),
                ("q35_attn_prep_rows", "draft_prep_rows"),
            ] {
                let f = module
                    .load_function(name)
                    .map_err(|e| driver_err("draft ring kernel", &e))?;
                fun.insert(slot, f.cu_function());
                functions.push(f);
            }
            window + 3
        } else {
            capacity
        };
        let emb = stream
            .clone_htod(embedding)
            .map_err(|e| driver_err("draft embedding", &e))?;
        let keys = stream
            .alloc_zeros::<f32>(capacity * 512)
            .map_err(|e| driver_err("draft keys", &e))?;
        let values = stream
            .alloc_zeros::<f32>(capacity * 512)
            .map_err(|e| driver_err("draft values", &e))?;
        let ctrl = stream
            .alloc_zeros::<i32>(N * 4)
            .map_err(|e| driver_err("draft positions", &e))?;
        Ok(Self {
            graphs: HashMap::new(),
            _weights: weights,
            _norms: norms,
            _embedding: emb,
            _keys: keys,
            _values: values,
            _functions: functions,
            ptr,
            fun,
            ctrl,
            packed,
            position: 0,
            window,
            capacity,
        })
    }

    // Draft scratch aliases only dead target activations. Use separate
    // K/V and positions: the target's KV and recurrence remain untouched.
    fn plan(&self, target: &Qwen4Resident, n: usize, predict: bool) -> Result<Vec<Op>> {
        let s = &target.stream;
        let rb = &target
            .prefill
            .as_ref()
            .ok_or_else(|| invalid("missing row scratch"))?
            .buffers;
        let b = &target.buffers;
        let m = n as i32;
        let last = (n - 1) as u64;
        let p = |buf: &CudaSlice<f32>| dptr(buf, s);
        let w = |name: &str| P(self.ptr[name]);
        let mut ops = Vec::new();
        let mut run =
            |name: &str, grid: (u32, u32, u32), threads: u32, smem: u32, args: Vec<Arg>| {
                ops.push(Op::Launch {
                    function: self.fun[name],
                    grid,
                    block: (threads, 1, 1),
                    shared: smem,
                    args,
                    phase: Qwen4ResidentPhase::Head,
                });
            };
        let ctrl = dptr(&self.ctrl, s);
        let state = p(&rb.state);
        let mixed = p(&rb.mixed);
        let keys = p(&self._keys);
        let values = p(&self._values);
        run(
            "q4m_norm",
            (n as u32, 2, 1),
            256,
            0,
            vec![
                P(state),
                P(dptr(&self._embedding, s)),
                P(ctrl),
                w("pre_fc_norm_hidden.weight"),
                w("pre_fc_norm_embedding.weight"),
                P(p(&rb.xn)),
                P(mixed),
            ],
        );
        let rows = |count: i32, weight: Arg, input: Addr, out: Addr, height: i32, k: i32| {
            (
                (
                    per_rows(count as usize, 8),
                    per_rows(height as usize, 32),
                    1,
                ),
                vec![
                    weight,
                    P(input),
                    I(k),
                    P(out),
                    I(height),
                    I(k),
                    I(0),
                    I(0),
                    F(0.25),
                    I(count),
                    I(height),
                    I(0),
                ],
            )
        };
        for (count, name, x, y) in [
            (4 * m, "fc_hidden.weight", p(&rb.xn), state),
            (m, "fc_embedding.weight", mixed, p(&rb.branch)),
        ] {
            let (grid, args) = rows(count, w(name), x, y, 2048, 2048);
            run("q4r_gemv_bf16_warp_rows", grid, 256, 0, args);
        }
        run(
            "q4m_add",
            (32 * n as u32, 1, 1),
            256,
            0,
            vec![P(state), P(p(&rb.branch))],
        );
        let attn = "layers.0.attn_hyper_connection";
        let weight = |label: &str, key: &str| w(&format!("{label}.{key}.weight"));
        // HC prep in place, no pending injection before the draft layer.
        run(
            "q4r_hc_prep_rows",
            (4, n as u32, 1),
            256,
            0,
            vec![
                P(state),
                P(p(&rb.branch)),
                P(p(&rb.low_inject) + 1024),
                I(260),
                I(0),
                weight(attn, "hc_norm"),
                P(p(&rb.normed)),
                P(p(&rb.xn)),
                P(p(&rb.inverse)),
                I(2048),
                I(4),
                F(1e-6),
            ],
        );
        run(
            "q4r_hc_dots_rows",
            (per_rows(n, 8), 9, 4),
            256,
            0,
            vec![
                weight(attn, "input_mix_weight_down"),
                P(p(&rb.xn)),
                P(p(&rb.inverse)),
                P(p(&rb.partial)),
                I(260),
                I(2048),
                I(4),
                I(m),
            ],
        );
        run(
            "q4r_hc_combine_rows",
            (per_rows(n * 260, 256), 1, 1),
            256,
            0,
            vec![
                P(p(&rb.partial)),
                P(p(&rb.low_inject)),
                I(260),
                I(260),
                I(4),
                I(256),
                F(0.25),
                I(m),
            ],
        );
        run(
            "q4r_hc_up_combine_rows",
            (256, per_rows(n, 8), 1),
            256,
            0,
            vec![
                weight(attn, "input_mix_weight_up"),
                P(p(&rb.low_inject)),
                I(260),
                P(p(&rb.normed)),
                P(mixed),
                I(2048),
                I(4),
                I(256),
                I(m),
            ],
        );
        for (key, out, height) in [
            ("q_proj", &rb.fused_query, 8192),
            ("k_proj", &rb.key, 512),
            ("v_proj", &rb.value, 512),
        ] {
            let (grid, args) = rows(
                m,
                weight("layers.0.self_attn", key),
                mixed,
                p(out),
                height,
                2048,
            );
            run("q4r_gemv_bf16_warp_rows", grid, 256, 0, args);
        }
        run(
            "q35_attn_prep_rows",
            (18, n as u32, 1),
            256,
            1024,
            vec![
                P(p(&rb.fused_query)),
                P(p(&rb.key)),
                P(p(&rb.value)),
                weight("layers.0.self_attn", "q_norm"),
                weight("layers.0.self_attn", "k_norm"),
                P(p(&b.inv_freq)),
                P(p(&rb.query)),
                P(p(&rb.attention_gate)),
                P(keys),
                P(values),
                P(ctrl),
                I(16),
                I(2),
                I(256),
                I(64),
                F(1e-6),
            ],
        );
        if !predict {
            return Ok(ops);
        }

        // Keep absolute RoPE positions and cache writes. Shift only the
        // attention read base, using the independent relative length in ctrl[2].
        let ring = self.capacity < target.max_context;
        let skip = if ring {
            0
        } else {
            (self.position + n).saturating_sub(self.window) as u64
        };
        run(
            "q35_attention",
            (16, 1, 1),
            256,
            to_u32(self.window * 4, "draft attention scratch")?,
            vec![
                P(p(&rb.query) + last * 4096 * 4),
                P(keys + skip * 512 * 4),
                P(values + skip * 512 * 4),
                P(p(&b.attended)),
                P(ctrl + last * 16 + if ring { 0 } else { 8 }),
                I(16),
                I(2),
                I(256),
                F(0.0625),
            ],
        );
        run(
            "q35_sigmoid_mul",
            (16, 1, 1),
            256,
            0,
            vec![
                P(p(&b.attended)),
                P(p(&rb.attention_gate) + last * 4096 * 4),
                I(4096),
            ],
        );
        let gemv = |weight: Arg, x: Addr, y: Addr, m: i32, k: i32| {
            vec![
                weight,
                P(x),
                P(y),
                I(m),
                I(k),
                I(0),
                I(0),
                F(0.25),
                I(m),
                I(0),
            ]
        };
        run(
            "q4r_gemv_bf16_warp",
            (256, 1, 1),
            256,
            0,
            gemv(
                weight("layers.0.self_attn", "o_proj"),
                p(&b.attended),
                p(&b.branch),
                2048,
                4096,
            ),
        );
        let expert_ids = P(dptr(&b.expert_ids, s));
        for (label, source, output, inject, count) in [
            (
                "layers.0.mlp_hyper_connection",
                state + last * 8192 * 4,
                p(&b.state),
                p(&rb.low_inject) + (last * 260 + 256) * 4,
                260,
            ),
            (
                "hyper_connection_mixer",
                p(&b.state),
                state,
                p(&b.low_inject) + 1024,
                256,
            ),
        ] {
            run(
                "q4r_hc_down",
                (per_rows(count, 8), 4, 1),
                256,
                8192,
                vec![
                    P(source),
                    P(output),
                    P(p(&b.branch)),
                    P(inject),
                    I(1),
                    weight(label, "hc_norm"),
                    weight(label, "input_mix_weight_down"),
                    P(p(&b.partial)),
                    P(p(&b.normed)),
                    I(count as i32),
                    I(2048),
                    I(4),
                    F(1e-6),
                ],
            );
            run(
                "q4r_hc_up",
                (256, 1, 1),
                256,
                count as u32 * 4,
                vec![
                    weight(label, "input_mix_weight_up"),
                    P(p(&b.partial)),
                    P(p(&b.low_inject)),
                    P(p(&b.normed)),
                    P(p(&b.mixed)),
                    I(count as i32),
                    I(2048),
                    I(4),
                    I(256),
                    F(0.25),
                ],
            );
            if count == 256 {
                break;
            }
            run(
                "q4r_gemv_bf16_warp",
                (33, 1, 1),
                256,
                0,
                gemv(
                    w("layers.0.mlp.gate.weight"),
                    p(&b.mixed),
                    p(&b.router_logits),
                    257,
                    2048,
                ),
            );
            run(
                "q4_router_topk",
                (1, 1, 1),
                128,
                0,
                vec![
                    P(p(&b.router_logits)),
                    expert_ids,
                    P(p(&b.expert_weights)),
                    U(1),
                    U(256),
                    U(8),
                ],
            );
            for (key, shared, x, y, rows, k, stride) in [
                (
                    "gate_up_proj",
                    "gate_proj",
                    &b.mixed,
                    &b.expert_gate_up,
                    1024,
                    2048,
                    0,
                ),
                (
                    "down_proj",
                    "down_proj",
                    &b.expert_act,
                    &b.expert_out,
                    2048,
                    512,
                    512,
                ),
            ] {
                let base = format!("layers.0.mlp.experts.{key}");
                let (dense, d2, scales) = if self.packed {
                    (P(0), w(&format!("{base}.d2")), w(&format!("{base}.scale")))
                } else {
                    (w(&base), P(0), P(0))
                };
                run(
                    "q4m_experts",
                    (rows as u32 / 8, 8, 1),
                    256,
                    0,
                    vec![
                        dense,
                        d2,
                        scales,
                        expert_ids,
                        P(p(x)),
                        P(p(y)),
                        I(rows),
                        I(k),
                        I(stride),
                        I(i32::from(self.packed)),
                    ],
                );
                run(
                    "q4r_gemv_bf16_warp",
                    (rows as u32 / 8, 1, 1),
                    256,
                    0,
                    gemv(
                        weight("layers.0.mlp.shared_expert", shared),
                        p(x) + 8 * stride as u64 * 4,
                        p(y) + 8 * rows as u64 * 4,
                        rows,
                        k,
                    ),
                );
                if stride == 0 {
                    run(
                        "q4_expert_swiglu",
                        (18, 1, 1),
                        256,
                        0,
                        vec![P(p(&b.expert_gate_up)), P(p(&b.expert_act)), U(9), U(512)],
                    );
                }
            }
            run(
                "q4r_moe_combine",
                (8, 1, 1),
                256,
                0,
                vec![
                    P(p(&b.expert_out)),
                    P(p(&b.expert_weights)),
                    P(p(&b.router_logits)),
                    P(p(&b.branch)),
                    I(2048),
                    I(8),
                    I(256),
                ],
            );
        }
        // Shared target vocabulary projection and exact resident argmax.
        // Skip its two HC launches; draft has its own final mixer.
        let head = &target.head;
        let head = target.screen.as_ref().map_or(head, |s| &s.ops);
        ops.extend(head.iter().skip(2).cloned());
        Ok(ops)
    }
}

impl Qwen4Resident {
    /// Attach the fixed-geometry experimental draft. All buffers remain
    /// owned by this executor, and are never shared across CUDA contexts.
    #[doc(hidden)]
    pub fn attach_mtp(
        &mut self,
        device: &CudaBackend,
        embedding: &[u16],
        packed: bool,
        read: impl FnMut(&str, &str, &[usize]) -> Result<Vec<u8>>,
    ) -> Result<()> {
        if self.draft.is_some() {
            return Err(invalid("draft already attached"));
        }
        self.draft = Some(Draft::new(self, device, embedding, packed, read)?);
        eprintln!("Qwen4 Oxide MTP active; packed={packed}");
        Ok(())
    }

    /// Consume a prompt chunk whose draft rows are strictly older than
    /// the first possible attention window. Target state still advances.
    #[doc(hidden)]
    pub fn mtp_skip_old(
        &mut self,
        embeddings: &[f32],
        ple: &[f32],
        prompt_len: usize,
    ) -> Result<bool> {
        let Some(d) = self.draft.as_ref() else {
            return Ok(false);
        };
        let n = embeddings.len() / H;
        if prompt_len > self.max_context
            || self.position != d.position
            || n == 0
            || self.position + n > prompt_len.saturating_sub(d.window)
        {
            return Ok(false);
        }
        self.feed_rows(embeddings, Some(ple))?;
        self.draft.as_mut().unwrap().position = self.position;
        Ok(true)
    }

    /// Consume a prompt body chunk and initialize only its shifted K/V.
    #[doc(hidden)]
    pub fn mtp_prefix(&mut self, embeddings: &[f32], ple: &[f32], shifted: &[u32]) -> Result<()> {
        if shifted.len() * H != embeddings.len()
            || self
                .draft
                .as_ref()
                .is_none_or(|d| d.position != self.position)
        {
            return Err(invalid("misaligned MTP prefill"));
        }
        self.feed_device_hc(embeddings, ple)?;
        self.mtp_advance(shifted, false)?;
        Ok(())
    }

    /// Advance the draft on the final HC rows left by the target. Deeper
    /// proposals use only draft residuals; their KV is never committed.
    #[doc(hidden)]
    pub fn mtp_propose(&mut self, shifted: &[u32], depth: usize) -> Result<Vec<u32>> {
        if !(1..=3).contains(&depth)
            || shifted.is_empty()
            || shifted.len() > 4
            || self
                .draft
                .as_ref()
                .is_none_or(|d| d.position + shifted.len() != self.position)
            || self.position + depth > self.max_context
        {
            return Err(invalid("invalid MTP depth or cache position"));
        }
        let mut token = self.mtp_advance(shifted, true)?;
        let mut proposals = Vec::with_capacity(depth);
        for i in 0..depth {
            if matches!(token, 248044 | 248046) {
                break;
            }
            proposals.push(token);
            if i + 1 < depth {
                token = self.mtp_advance(&[token], true)?;
            }
        }
        self.draft.as_mut().unwrap().position = self.position;
        Ok(proposals)
    }

    /// Allocated draft key and value bytes, excluding the target.
    #[must_use]
    pub fn draft_kv_bytes(&self) -> usize {
        self.draft
            .as_ref()
            .map_or(0, |d| (d._keys.len() + d._values.len()) * 4)
    }

    pub(super) fn prepare_draft(&mut self) -> Result<()> {
        for n in 1..=verify::MAX_ROWS {
            let d = self
                .draft
                .as_ref()
                .ok_or_else(|| invalid("missing draft"))?;
            if !d.graphs.contains_key(&(n, true)) {
                let graph = self.capture_graph(&d.plan(self, n, true)?)?;
                graph
                    .upload()
                    .map_err(|e| driver_err("upload Qwen4 draft graph", &e))?;
                self.draft.as_mut().unwrap().graphs.insert((n, true), graph);
            }
        }
        Ok(())
    }

    fn mtp_advance(&mut self, ids: &[u32], predict: bool) -> Result<u32> {
        let n = ids.len();
        let d = self
            .draft
            .as_ref()
            .ok_or_else(|| invalid("missing draft"))?;
        if n == 0
            || n > N
            || d.position + n > self.max_context
            || ids.iter().any(|&id| id as usize >= self.vocab)
        {
            return Err(invalid("invalid MTP input"));
        }
        let key = (n, predict);
        // Captured attention pointers are valid only before the window slides.
        let cache =
            n <= 4 && (d.capacity < self.max_context || !predict || d.position + n <= d.window);
        let plan = if cache && d.graphs.contains_key(&key) {
            None
        } else {
            Some(d.plan(self, n, predict)?)
        };
        if cache && let Some(ops) = plan.as_ref() {
            let graph = self.capture_graph(ops)?;
            self.draft.as_mut().unwrap().graphs.insert(key, graph);
        }
        let d = self.draft.as_mut().unwrap();
        let mut ctrl = Vec::with_capacity(n * 4);
        for (i, id) in ids.iter().enumerate() {
            ctrl.extend([
                (d.position + i) as i32,
                *id as i32,
                (d.position + i).min(d.window - 1) as i32,
                d.capacity as i32,
            ]);
        }
        self.stream
            .memcpy_htod(&ctrl, &mut d.ctrl.slice_mut(..4 * n))
            .map_err(|e| driver_err("draft input", &e))?;
        if cache {
            d.graphs[&key]
                .launch()
                .map_err(|e| driver_err("draft graph", &e))?;
        } else {
            for op in plan.unwrap() {
                op.run(self.stream.cu_stream())?;
            }
        }
        d.position += n;
        let mut out = [0];
        if predict {
            self.stream
                .memcpy_dtoh(&self.buffers.token, &mut out)
                .map_err(|e| driver_err("draft prediction", &e))?;
        }
        Ok(out[0])
    }
}
