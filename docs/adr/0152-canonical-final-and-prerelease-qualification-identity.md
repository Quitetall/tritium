# Canonical final and prerelease identity in qualification tooling

Status: **PROPOSED implementation amendment**, 2026-10-23. Clarifies ADR0033's
final v1.1 release path; not human acceptance, qualification or publication approval.

Implementation candidate: product c675b368, normally pushed. Local committed
CPU checks passed683 script tests,958 installed-wheel tests (15 explicitly
skipped) and two actual Rust/installed-Python producer-receiver probes (18 Python
cases each). The exact local optimized wheel and failed/corrected attempts are
preserved in the canonical-release-cpu-c675b368-20261023 verification archive.
The same-source advisory scan failed three ZIP advisories; the complete run
retained exit2 for that unwaived obligation. This is not clean/minimum-version,
physical-backend/deployment, model-quality, independent or release acceptance.

An unpublished release candidate cohort is an exact source/version/byte inventory
awaiting qualification and activation; it is not synonymous with a SemVer `-rc.N`
label. Cargo.toml is the canonical release-version source. The existing version
checker accepts final versions, and release.yml resolves `v*` tags, but fourteen
packaging/qualification consumers still reject everything except1.1.0-rc.N. A
final1.1.0 cohort therefore cannot traverse those consumers even with correct
evidence. Do not solve this by relabeling old RC receipts or rebuilding packages
after qualification under a different version.

Use one internal version-policy module across the checker, launchers, candidate
assembly/status, wheel aggregation/smoke, crate/npm/chart packaging, OCI/security/
Kubernetes, native browser-reference and CUDA dispatch qualification. Accept
canonical Cargo `X.Y.Z` and `X.Y.Z-rc.N`, with each numeric component nonnegative
and without leading zeros. Reject bare0, partial versions, tag prefixes, PEP440
spelling at Cargo seams, whitespace, arbitrary prerelease/build suffixes and
wrong types. Derive PEP440 wheel spelling only at the existing wheel seam.
Retain the version checker's callable compatibility surface; avoid copying new
regular expressions into each consumer. Shared syntax does not authorize new
model scopes, future release policies, channels or publication.

Keep all envelope equality, inventory completeness, source cleanliness, artifact
hashes/signatures, hardware/device and numerical/fault/security/independent gates
unchanged. A receipt for1.1.0-rc.2 must still refuse against a1.1.0 candidate and
vice versa, even if payloads look similar. Existing RC receipts remain immutable
and readable for their original cohort only. Do not rewrite evidence or generated
projections, waive findings, fabricate approvals, create tags or publish packages.
The semver comparison baseline is deliberately pinned historical input and is
not a live release-format validator; leave it alone.

Implementation sequence:

1. Introduce and test the in-process canonical version policy, including zero
   components, final/RC syntax and wheel spelling; use actual caller seams.
2. Integrate check-release-version.py and the Stage7 launcher without changing
   CLI signatures or passing a new version source from callers.
3. Integrate the fourteen identified RC-only consumers: assemble-release-candidate,
   generate-release-inputs, release-status, wheel-functional-smoke,
   aggregate-wheel-smoke, qualify-crate-archives, qualify-npm-compatibility,
   package-helm-chart, qualify-oci-security, qualify-oci-runtime,
   qualify-kubernetes-deployment, produce-browser-native-reference,
   qualify-torch-dispatch-cuda and verify-torch-dispatch-cuda-receipt.
4. Repair isolated source-fixture dependency inventories and add final-version
   positive cases plus RC/final cross-cohort refusal at the owning interfaces.
   Keep existing negative gate, source, digest and no-clobber cases intact.
5. Run the owning local tests and source projection/version/workflow gates on
   committed source. Full packaging/hardware/model/deployment and independent
   receipts still require actual exact-cohort execution; mocks are not those
   receipts. Reconcile and rebuild the final cohort before activation.

Independent expressions were rejected because their current drift already blocks
shipping; accepting any nonempty string was rejected because identity syntax is
part of admission. Restricting every consumer to RC labels was rejected because
it prevents qualification of the expressly required full release. This amendment
changes accepted release-label syntax, not empirical thresholds or equality.
Rollback reverts the internal policy/consumer code and unpublished candidates;
never edit sealed evidence, move published tags or replace registry versions.
