# OdinTORCH roadmap

## Implemented and verified architecture (2026-12-17)

- **Odin-owned core (`core/core.odin`, `core/ops.odin`)**: generation-checked
  `Tensor_Id` and `Storage_Id` registries backed by stable fixed-size entry
  chunks (pointer stability under growth), free-list reuse with generations,
  configurable initial capacities, memory diagnostics and deterministic
  shutdown; `retain`/`release` refcounting, centralized semantic validation,
  and provider-aware primitive operations whose shape, dtype, layout,
  broadcasting and device semantics originate in Odin.
- **Coherent provider contract (`core/provider.odin`)**: `Exec_Request` and
  `Provider_Ops` execution interface with result-contract validation and
  independent actual-output verification (`Actual_Output_Metadata`). Storage
  capabilities and computational kernel capabilities are distinct contracts,
  with a separate kernel-only provider registry. The pure Odin `Native_CPU` provider
  (including dtype-specific exact integer execution) and the LibTorch primitive
  provider register beneath the same contract; LibTorch public calls no longer
  delegate metadata or autograd semantics.
- **Odin-owned differentiation (`core/autograd.odin`)**: reverse-mode graph
  across `Native_CPU` and `LibTorch` including extended backward operations,
  explicit gradient seed validation, `create_graph` higher-order derivatives
  (`exp(x)`, `x^3`), `retain_graph`, `retain_grad`, `zero_grad`, `clear_grad`,
  `no_grad`, and Futhark-backed tracked adapters on both providers.
- **Futhark containment (`futhark/futhark.odin`, `futhark/worker`)**: all four
  kernels and all four tensor adapters run in an independently spawned worker
  executable (no in-process fork) over bounded non-blocking pipes with an
  execution deadline, checked waitpid termination/kill/reap and deterministic
  cleanup; OOM, abort, signal, timeout and short-write failures become
  recoverable `try_*` errors and normal wrappers panic with the contained
  error. Futhark registers as a kernel-only provider without storage
  callbacks.
- **Perl-owned verification (`tests/run.pl`, `tests/convergence/run.pl`,
  `tests/adversarial/run.pl`, `tests/verification/Observations.pm`)**: TAP
  driver with PyTorch oracle serialization, independently specified 38-entry
  oracle and 30-entry native observation inventories rejecting missing,
  duplicate, malformed or unexpected results, strict lexical validation of
  numerical observations, exact canonical-string integer comparison, analytical
  math, metamorphic invariants, differential provider checks, comparator
  self-tests, OOM fault injection, a seven-requirement convergence regression
  suite, and adversarial regressions for OT-001..OT-005 and storage/kernel
  capability separation.

## Remaining research and next steps

1. **Broaden compound & provider operations**: add `var`/`std`, gather/scatter,
   and `Bool`/`F16`/`BF16`/complex dtypes using Odin-owned semantics.
2. **Forward-mode AD**: evaluate dual-number / forward-mode differentiation in
   `odintorch:core`.
3. **Futhark expansion**: expand rank/dtype coverage and evaluate Futhark GPU
   backends only after GPU hardware validation.
4. **ROCm/HIP & CUDA validation**: blocked on real GPU hardware and matching
   LibTorch GPU builds; keep rejecting GPU requests without CPU fallback.
5. **Kernel-provider integrations**: use the kernel-only `Kernel_Provider_Ops`
   registry for future BLAS, LAPACK, ROCm and CUDA kernels without requiring
   them to implement artificial tensor storage.
