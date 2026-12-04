# Load QTEA models with explicit host-orchestrated CUDA matrix execution

Status: **PROPOSED implementation candidate**, 2026-10-26. Continues ADR0172;
not a fully resident graph, performance/quality qualification or release approval.

Add an explicit CUDA model profile rather than changing the existing host QTEA
defaults. Share one checked encoded CUDA allocation per unique matrix blob across
projections, embedding gather and tied unembedding. Stream one encoded host tensor
at a time into that allocation; do not first retain the complete CPU model or
reconstruct dense matrix weights. Retain original vectors/higher-rank preserved
tensors on the host, including hybrid recurrent/convolution state parameters.
All QTEA matrix operations use the exact ordered primitive, not CPU fallback.

Plan the complete unique encoded-device sum and preserved-host payload plus largest
encoded upload before allocating device weights. Check actual host Vec capacities
during loading. Separate device weight, live host weight-load and per-call host/
device staging caps; metadata, transient byte-to-vector decoding, runtime activations/
caches, driver/modules/events/allocator overhead and other concurrent models are
excluded and remain separate domains. These are logical limits, not physical VRAM
or process peak evidence. Final source verification and ordinary text/cache/schema
admission remain mandatory before publishing a model-loaded observation.

Expose a distinct host-orchestrated-CUDA observation: attention, norms, residual
state and orchestration remain on the CPU, while packed projections, gather and
unembedding execute on CUDA. Do not label this fully resident or fast. A requested
CUDA profile requires the feature and a concrete valid CUDA backend, with no
automatic selection, dense fallback or silent host substitution. Unsupported builds
refuse before model/device loading. Existing host profiles retain their grammar,
behavior and observation. New CUDA standard/hybrid request profiles explicitly
select device and caps; CLI backend selection must agree with the profile.

Reuse the standard and hybrid model assemblers, complete owner inventory, tokenizer,
cache and MTP admission. Retained MTP stays Unverified: synthetic parity is not
official-Qwen drafter acceptance. Reject packed CUDA weights as training masters;
inference support does not imply autograd or inspectable latent parameters.

Verify small standard tied/untied and hybrid language/MTP model parity through the
public loading/forward/text paths on a real device, source/late failure, sharing,
resource caps and wrong-backend refusal. Explicit physical tests must fail, not
skip, without the device. No pretrained/cloud campaign is authorized. Preserve
wire/package identities and host behavior. Rollback removes the additive profiles,
CUDA storage variants and owner target while keeping all existing carriers/host
loads valid. Resident activation chaining, GPU/out-of-core fitting and independent
empirical/security/public activation gates remain open.
