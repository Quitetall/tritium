# Public native refinement over bounded data and recorded Rust execution

Status: **PROPOSED implementation candidate**, 2026-10-22. Extends ADR0119–0125;
not independent empirical/source/objective authentication or release activation.

Dispatch `tritium.torch.refine` by actual artifact/config kind. NativeModelConversion
requires a distinct frozen NativeRefinementConfig, explicit parent level, complete
ScaleOnly native plan, original dense CPU teacher, existing work directory and new
output directory. Keep legacy RefinementConfig/RefinementResult behavior and gates
unchanged; never reinterpret a native child as legacy PTQ. Native refined-parent
chaining and code/PV remain explicit subsequent work, not silently approximated.

Reuse native_scale_training, actual recorded steps, bundle save/recovery and common
immutable child publication. No second optimizer, latent dense student master or
legacy plane resealing. Teacher may be used as the private receiver shell, but is
not cast/moved/updated. Restore its original training flags on all exits. Require
actual persistent-state digest to match the original immutable Torch source
catalog and explicit plan teacher_source to equal parent.source. Check topology,
tensor identities/versions throughout and full actual state digest before commit.
This is source consistency with the admitted catalog, not official model identity,
arbitrary-forward-code authentication or permission to repair a mutating teacher.

Version the built-in logit KD objective: matching nonempty CPU f16/bf16/f32 outputs,
f32 log-target KL times temperature squared for multiple logits, scalar/one-logit
MSE otherwise. Apply matching binary attention_mask and labels!=-100 masks when
present; reject empty support or mismatched masks. Clamp floating KL roundoff at
zero per position. Bound loss workspace before casts/softmax by explicit logical
max_loss_bytes. Objective ID is SHA256 of canonical profile bytes with a distinct
domain. Native plan objective must equal the helper-produced ID; no arbitrary
callback is mislabeled this objective or independently authenticated.

Window IDs use a separate domain-separated SHA256 typed, length-framed tree:
distinguish container kinds/lengths/keys/scalar types and preserve existing bounded
raw tensor hashing. Snapshot ordinary CPU data under explicit window/node/depth
ceilings; preserve value bits without retaining whole training data. Materialize
only the declared bounded validation windows; stream exactly the complete ordered
training schedule once, checking prefix identities but skipping old computation
when resuming. No implicit cycling or unbounded tuple(data). Reject missing/extra
windows, identity mismatch and input mutation before/after forward/backward.
Input identity is typed value semantics, not arbitrary Python object behavior.

Evaluate actual original parent and terminal candidate on the same protected
validation snapshots, using frozen validation weights. Refuse nonfinite values
and aggregate held-out regression before child publication. Do not silently
restore an earlier cursor under a different frozen plan or invent a passing child.
On resume, use frozen parent inference for predecessor evaluation, not a throwaway
optimizer or the recovered candidate as its own baseline. Passing this observed
guard is not independent quality qualification: return the existing distinct
NativeModelRefinement with unqualified flags and actual per-window observations.

Optional checkpoint steps/limits are explicit configuration, not a default save
cadence. Caller supplies an existing durable checkpoint root outside work/parent/
output; save only new scheduled cursors into new step directories through common
TNSB publication. Optional callback receives only the frozen saved descriptor,
not the trainer; callback failure leaves that committed recovery bundle, no child.
Resume must preserve the exact plan and replayed history. Do not automatically
prune/rewrite older bundles. Each save copies its full prefix with declared caps.

Close only owned trainer/journal work on success/failure; preserve caller model,
parent/output/checkpoint artifacts and unrelated files. Reject path overlap and
preexisting output before expensive work. Validate positive exact resource keys
for loading/training, publication, data and optional checkpoints. Logical limits
exclude metadata heap, framework/allocator/page cache and aggregate RSS. Pending
graphs/RNG/data-loader/nonpersistent Python state remain outside recovery scope.
Cleanup refusal after a committed child is an operational warning on the returned
descriptor, not a fabricated failed commit or changed immutable evidence. Preserve
the original error on precommit failure even if later cleanup also refuses.

Test installed clean-commit wheel through the public refine path: actual KD/backward,
one-level immutable publication, exact manual-driver parity, masks/strided/typed
hashes, bounded streaming/validation, teacher/parent immutability, checkpoint
interruption/recovery, held-out rejection, malformed data/limits/paths and unchanged
legacy tests. Include tied multiowner tiny HF language model. Full Qwen/MTP, native
code/PV, objective/data/teacher attestation, GPU/out-of-core, physical/runtime,
hosted CI/security/second-machine and human activation remain required.
