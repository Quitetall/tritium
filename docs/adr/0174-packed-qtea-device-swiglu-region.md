# Keep packed QTEA SwiGLU activation regions on CUDA

Status: **PROPOSED implementation candidate**, 2026-10-26. Extends ADR0073's
explicit numerical opt-in and ADR0173's packed model target; not whole-graph
residency, quality/performance/physical-memory qualification or release approval.

Add one bounded device SwiGLU operation over three checked immutable QTEA handles.
Reuse the ordered separate-rounding packed matrix kernel for gate, up and down;
retain input, gate/up and final output on device. Use device-f32
`(z / (1 + expf(-z))) * up`, with explicit RN add/divide/multiply and subnormal
preservation. Device expf is not host-bit-identical, so this is a distinct explicit
numerical mode, never a default arithmetic change or an alias for the host oracle.

Use the existing consumed-builder `with_device_swiglu()` opt-in at the actual NN
SwiGLU seam when all three projections are packed CUDA QTEA. Disabled/unsupported
regions retain their existing path. Once selected, context/shape/cap/numeric/device
errors are errors, not fallback. No environment/global toggle is introduced.
New standard/hybrid `qtea-cuda-swiglu-host-load.v1` profiles select the builder and
distinct `qtea-cuda-ordered-device-swiglu-host-orchestrated` observation. Existing
host and ordered-host CUDA request profiles/labels/arithmetic remain unchanged.
The mode accelerates eligible SwiGLU regions, not other activation families or a
fully resident model; attention/norms/state/orchestration remain host-side.

Preflight same-context handles, exact geometry, u32 kernel ABI, finite input,
checked positive caps and all requested staging before device allocation. Use the
minimum staging limits of the three selected NN owners. Private per-call scratch
retains input, two hidden arrays, output and a four-byte error flag, without a
weight shadow or retained workspace cache. Report exact logical requested buffers
and unique encoded weight bytes, not physical VRAM/RSS. One input upload plus final
output and four-byte status readbacks replace intermediate activation transfers.
Host staging includes actual output Vec capacity plus the four-byte status value.
Driver/module/event/shared-memory/allocator overhead, caller buffers, other model
weights and concurrent calls are excluded, not silently admitted.

The activation kernel flags nonfinite gate/up/results. Validate flag and finite
readback before copying caller output; failures leave output unchanged. Empty
calls still validate context, geometry and positive limits. Do not poison/reset
contexts or weaken existing bit-exact matrix/host-profile gates.

Verify actual NN dispatch, default continuity, cap/shape/foreign-context refusal,
empty/repeated calls, numeric overflow transactionality and explicit profile
selection. Physical tiny-region/model tests compare the opt-in numerical mode to
the ordinary packed path with preregistered fixture absolute/relative1e-4 bounds
(ADR0073 precedent), with nonzero/cancellation diagnostics; no universal quality
bound is inferred. Keep original-profile bit tests unchanged. Test cold CLI/chat
when the profile is selected, preserving Unverified MTP status. No large/pretrained
fit or cloud run is authorized. Rollback removes the additive region/profiles;
old carriers and default execution remain valid. Full residency, optimized matrix
throughput, GPU/out-of-core fitting and independent empirical gates remain owed.
