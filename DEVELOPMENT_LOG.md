# OdinTORCH Development Log

Newest entries at the top. Record environment, decisions, failures and
reproducible test results. Do not rewrite history to make unverified behavior
look tested.

## 2026-12-17 — Kernel dispatch contract, minimal provider, worker edges, integer scalar promotion and registry shutdown

### Changes made

- **Failing tests first (`6232796`):** added `kernel_provider_probe`,
  `scalar_promotion_probe`, extended `registry_probe` and
  `containment_probe`, and updated `tests/adversarial/run.pl`. The baseline
  failed as expected: OT-002 shutdown leaked and aliased stale handles, kernel
  and scalar probes failed to build due to missing contracts/API, and worker
  checks reported `SIGPIPE_HANDLED=0` plus inherited peer pipe descriptors.
  Probe gradient calls use explicit same-shape gradient seeds because backward
  on non-scalar outputs requires a seed.
- **Kernel execution contract (`core/provider.odin`, `core/ops.odin`,
  `core/autograd.odin`):** `Kernel_Provider_Ops` now requires non-null
  `execute`; `Kernel_Request`/`Kernel_Result` define raw-byte input execution
  with independently reported result metadata and owned data bytes;
  `kernel_dispatch` validates provider id, capability, request counts and
  dimensions, executes, validates actual result metadata and byte count, and
  destroys the result. Generic `op_kernel_vector_add`/`saxpy`/`row_sum`/
  `matmul` create output storage through the input tensor provider and attach
  Odin-owned gradient nodes; `create_f32_from_bytes` creates validated output
  storage.
- **Minimal independent provider (`providers/minimal_kernel/main.odin`):**
  registers `minimal_vector_add` with only F32 `Vector_Add`, no storage
  callbacks and no tensor framework. Probe demonstrates registration,
  capability selection, direct dispatch, validation failure rejection and
  Odin-owned gradients on Native_CPU and LibTorch.
- **Futhark migration and worker hardening (`futhark/futhark.odin`):**
  `futhark_kernel_ops` sets `futhark_execute_kernel`; slice and tensor paths
  dispatch through `core.kernel_dispatch` and generic `op_kernel_*` operations
  with validated output storage and Odin gradients. `isolated_execute` ignores
  SIGPIPE before communication, and all four worker pipe FDs receive
  `FD_CLOEXEC` immediately after creation. Worker probes verify parent survival
  with contained `Futhark: isolated worker ...` error after worker death during
  transmission, and concurrent workers observe no peer descriptors.
- **Integer scalar promotion (`core/provider.odin`, `core/ops.odin`,
  `core/autograd.odin`, `core/native_provider.odin`, `torch/*`,
  `bridge/*`):** added `Scalar_Kind`/`scalar_i64`, `prim_scalar_i64`,
  `op_scalar_i64`, public `add_scalar_i64`/`sub_scalar_i64`/`mul_scalar_i64`,
  native exact integer paths, and explicit scalar casts in the LibTorch bridge
  (`ot_tensor_{add,sub,mul}_scalar_i64`). Integer tensors preserve dtype with
  I32 scalar truncation and wrapping arithmetic; floating tensors convert the
  scalar to their dtype; floating scalar with integer tensor remains F32.
  Probe checks exact I64 values above 2^53, I64/I32 wrapping overflow, F32/F64
  scalar rounding, dtype preservation and gradients with parity across
  Native_CPU and LibTorch.
- **Registry shutdown and stale handles (`core/core.odin`):** `registry_shutdown`
  releases all remaining live tensors (consuming graph-held references and
  unlinking nodes), releases remaining orphan storages including native/owned
  resources, then frees chunks and free lists. Monotonic tensor/storage
  generation serials survive shutdown and reinitialization so stale handles
  fail even when slot indices are reused. Probe verifies live graph cleanup,
  tracking-allocator memory return, reinit index reuse, stale tensor/storage
  rejection and harmless stale release.
- **Documentation:** README, ARCHITECTURE, DECISIONS (ADR-015), ROADMAP, AGENTS
  and this log describe the implemented contracts and verified behavior.

### Verified results

- `perl tests/adversarial/run.pl`: **exit 0, 9/9 subtests**, including kernel
  dispatch/minimal provider (`KERNEL_PROVIDER_PROBE_OK`), integer scalar
  precision/parity (`SCALAR_PROMOTION_PROBE_OK`), registry shutdown/stale
  handles (`REGISTRY_PROBE_OK`), and worker SIGPIPE/descriptor isolation
  (11/11).
- `perl tests/convergence/run.pl`: **exit 0, 7/7 requirements**, including
  documentation reconciliation after these updates.
- `perl tests/run.pl --backend all`: **exit 0, 8/8 top-level TAP subtests**,
  covering comparator self-tests, inventories, Futhark `c` and `multicore`,
  Native_CPU without LibTorch/Futhark, differential provider equivalence,
  convergence and the nine-subtest adversarial suite.

## 2026-12-17 — Adversarial corrections OT-001..OT-005 and provider capability split

### Changes made

- **Failing tests first (`tests/adversarial/run.pl` and probes)**: committed
  `4932da5` added Perl-controlled adversarial regressions for OT-001..OT-005
  and capability separation before implementing corrections. The baseline
  failing suite failed all six subtests against the previous implementation.
- **OT-001 native integer execution (`core/native_provider.odin`)**: replaced
  f64-mediated integer paths with dtype-specific integer reads/writes and
  exact two's-complement wrapping helpers. Covered add/sub/mul, neg/abs,
  matmul, sum_all, sum_dim, min/max/argmax comparisons and index_select,
  including exact I64 above 2^53 and boundary/overflow values; i32 reductions
  promote to i64 and i32 matmul remains i32. Verified against independent
  expectations and LibTorch differentially.
- **OT-002 stable registry growth (`core/core.odin`)**: replaced the 65,536
  entry reserve with fixed-size heap chunks referenced by a dynamic chunk
  pointer array, free-list slot reuse, generation checks,
  `registry_configure_initial_capacities`, `registry_memory_stats` and
  deterministic `registry_shutdown`. Probe verifies pointer stability across
  deliberately repeated growth with capacities 3/2 and native memory return
  using `Tracking_Allocator` (zero bad frees).
- **OT-003 actual output validation (`core/provider.odin`,
  `core/native_provider.odin`, `torch/libtorch_provider.odin`,
  `bridge/include/odintorch.h`, `bridge/src/odintorch.cpp`)**: added
  `Actual_Output_Metadata`, `Provider_Ops.inspect_output`,
  `validate_actual_output` and verification-only
  `ot_tensor_inspect_metadata` returning actual `torch::Tensor` metadata.
  The registered request metadata check and actual provider output check are
  distinct; actual metadata never populates public semantics. Fixed layout
  agreement: clone/to_dtype produce compact offset-zero contiguous output while
  contiguous preserves an offset when input is already contiguous.
- **OT-004 Futhark containment (`futhark/futhark.odin`,
  `futhark/worker/main.odin`, `scripts/build.sh`)**: removed in-process fork
  containment. Kernels and tensor adapters now `posix_spawn` the standalone
  `odintorch_futhark_worker` executable, use a versioned binary framed protocol
  over bounded non-blocking pipes, enforce monotonic `OT_FUTHARK_TIMEOUT_MS`
  deadlines (default 10000 ms, max 600000 ms), check every waitpid result,
  SIGKILL and reap on timeout/failure, and close descriptors deterministically.
  Fault-injection shims target workers via `OT_FUTHARK_WORKER_PROCESS=1`.
- **OT-005 strict observations (`tests/verification/Observations.pm`,
  `tests/run.pl`)**: removed `0 + $_` coercion; numeric tokens are lexically
  validated before conversion (strict integer tokens with i32/i64 range checks
  for integer RESULT dtypes, strict decimal/exponent/nan/inf tokens for
  floating dtypes), integer RESULT values remain canonical decimal strings,
  and `compare_observations` moved into the module with exact canonical-string
  integer comparison. Malformed tokens fail before conversion.
- **Provider capability separation (`core/provider.odin`,
  `core/native_provider.odin`, `torch/libtorch_provider.odin`,
  `torch/torch.odin`, `futhark/futhark.odin`)**: split
  `Storage_Capabilities` from `Kernel_Capabilities`, added
  `Kernel_Provider_Ops`, `register_kernel_provider` and
  `kernel_provider_capabilities_for`. Futhark registers as kernel provider
  `"futhark"` with no storage provider registration; Native_CPU id is
  `"native_cpu"` and LibTorch id is `"libtorch_cpu"`.
- **Documentation**: reconciled `README.md`, `ARCHITECTURE.md`, `DECISIONS.md`
  (ADR-014), `ROADMAP.md` and `AGENTS.md` with the implemented corrections,
  containment protocol, registry design, strict observation parsing and
  storage/kernel capability contracts. Cleaned a Perl warning in the existing
  convergence fixture without changing its assertion.

### Verified results

Environment: Linux x86-64, no GPU. LibTorch/PyTorch 2.7.1+cpu, Odin
dev-2026-12, Futhark 0.30.1, Perl 5.36, CMake 4.5.1, clang 18.

- `./scripts/build.sh`: **exit 0** (bridge, Futhark kernels, standalone worker
  and Odin test binary all built).
- `perl tests/adversarial/run.pl`: **exit 0, 6/6 subtests**:
  - OT-001 native integer execution is dtype-specific and exact: **54/54**
  - OT-002 registry stable growth and memory release: **11/11**
  - OT-003 independent actual provider output validation: **7/7**
  - OT-004 bounded Futhark containment and deterministic cleanup: **11/11**
  - OT-005 observation lexical validation and exact integers: **23/23**
  - Storage/kernel capability separation and Futhark kernel-provider
    registration: **20/20**
- `perl tests/run.pl --backend all`: **exit 0, 8/8 top-level TAP subtests**:
  - Perl comparator self-tests (CI07): **13/13**
  - Oracle and native inventories independently specified: **4/4**
  - Futhark backend `c`: **94/94**
  - Futhark backend `multicore`: **94/94**
  - Native Odin CPU provider: **64/64**
  - Differential provider equivalence (Native Odin vs LibTorch): **61/61**
  - Architectural convergence regression suite: **2/2**
  - Adversarial corrections OT-001..OT-005 and provider capability
    separation: **1/1** (invokes standalone suite)
- `perl tests/convergence/run.pl`: **exit 0, 7/7 requirements**:
  Requirement 1 **38/38**, Requirement 2 **30/30**, Requirement 3 **15/15**,
  Requirement 4 **41/41**, Requirement 5 **5/5**, Requirement 6 **14/14**,
  Requirement 7 **5/5**.
- `build/bin/odintorch_odin_tests`: **exit 0** (`ODIN_TESTS_PASSED`).

## 2026-12-17 — Architectural convergence completion (requirements 1–7)

### Changes made

- **Provider contract (`core/provider.odin`, `core/ops.odin`)**:
  added `Exec_Request`/`Provider_Ops` execution interface, provider registry,
  result-contract validation, and Odin-owned creation/copy/data primitives.
  Public operations validate shape, dtype, layout, broadcasting and device
  semantics in Odin before invoking a provider.
- **LibTorch primitive provider (`torch/libtorch_provider.odin`,
  `torch/torch.odin`, `torch/c.odin`)**: rewrote the public API to dispatch
  through `core/ops.odin` and the Odin-owned autograd graph. The LibTorch
  provider implements only primitive execution, byte copy and zero mutation
  and creates tensors without LibTorch autograd. Added additive ABI v1
  `ot_tensor_zero_data` (`bridge/include/odintorch.h`,
  `bridge/src/odintorch.cpp`) for in-place gradient zeroing.
- **Unified differentiation (`core/autograd.odin`)**: added provider-neutral
  forward wrappers and backward cases for clone, contiguous, dtype/device
  conversion, slice and index_select; completed explicit-seed provider/device
  validation; removed direct native storage allocation from backward; fixed
  registry pointer invalidation during backward by reserving registry capacity
  and reacquiring graph entry state.
- **Futhark containment (`futhark/futhark.odin`)**: replaced the single
  isolated vector-add path with a generic disposable-worker runner for all four
  kernels and all four tensor adapters. Every path has a recoverable `try_*`
  API; normal wrappers panic with the contained `Futhark: isolated worker`
  error. Tensor adapters now attach Odin graph nodes on `Native_CPU` and
  `LibTorch` providers instead of rejecting tracked LibTorch inputs.
  `try_vector_add_isolated` remains as a compatibility alias and
  `futhark.capabilities()` reports the containment/kernel contract.
- **Verification integrity (`tests/verification/Observations.pm`,
  `tests/run.pl`, `tests/convergence/`)**: `tests/run.pl` now uses explicit
  independently specified 38-entry oracle and 30-entry native observation
  inventories; malformed, duplicate, missing and unexpected observations fail
  the inventory checks. Added the convergence regression suite as the final
  top-level subtest. Corrected arithmetic/input mismatches in the newly written
  convergence fixtures (analytic gradient signs/values for the probe inputs,
  non-leaf retained gradient equals ones, broadcast and matmul expectations,
  `try_matmul` mismatch probe shape, OOM injection environment, syntax fixes)
  while retaining all seven requirement checks.
- **Documentation**: reconciled `README.md`, `ARCHITECTURE.md`, `DECISIONS.md`
  (ADR-013), `ROADMAP.md` and `AGENTS.md` with the implemented provider
  contract, Odin-owned LibTorch differentiation, full Futhark containment,
  inventories and verified counts.

### Verified results

Environment: Linux x86-64, no GPU. LibTorch/PyTorch 2.7.1+cpu, Odin
dev-2026-12, Futhark 0.30.1, Perl 5.36, CMake 4.5.1, clang 18.

- `perl tests/run.pl --backend all`: **exit 0, 7/7 top-level TAP subtests**:
  - Perl comparator self-tests (CI07): **13/13**
  - Oracle and native inventories independently specified: **4/4**
  - Futhark backend `c`: **94/94** (includes 38 oracle + inventory, analytical,
    metamorphic, CTest, contracts, CI02 normal/OOM containment, investigative
    suite)
  - Futhark backend `multicore`: **94/94**
  - Native Odin CPU provider: **64/64** (30 native observations plus inventory
    and oracle checks)
  - Differential provider equivalence (Native Odin vs LibTorch): **61/61**
  - Architectural convergence regression suite: **2/2** (invokes focused suite)
- `perl tests/convergence/run.pl`: **exit 0, 7/7 requirements**:
  - Requirement 1 Odin-owned differentiation across providers: **38/38**
  - Requirement 2 Native-provider public API parity: **30/30**
  - Requirement 3 Odin-owned semantic validation and metadata: **15/15**
  - Requirement 4 Futhark containment on all supported paths: **41/41**
  - Requirement 5 Verification observation inventory integrity: **5/5**
  - Requirement 6 Coherent provider execution interface: **14/14**
  - Requirement 7 Documentation reconciled with implementation: **5/5**


## 2026-12-17 — Phase G: Documentation convergence and final verification

### Changes made

- Reconciled `README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `AGENTS.md`, and
  `DECISIONS.md` against the implemented Odin-owned computational architecture,
  provider boundaries (`Native_CPU`, `LibTorch`, Futhark `c`/`multicore`),
  Odin-owned reverse-mode differentiation, and Perl TAP verification.
- Added `core.registry_shutdown()` in `core/core.odin` and called it in
  `tests/native/main.odin`.

### Verified results

- `perl tests/run.pl --backend all`: **5/5 top-level TAP subtests passed**
  - Comparator self-tests (CI07): **13/13**
  - Futhark `c` backend: **93/93** (38 PyTorch oracle checks, 4 analytical math checks, 5 metamorphic checks, CTest 2/2, Contracts 18/18, CI02 normal + OOM fault-injection containment, CI01/CI03/CI04/CI05/CI07 investigative suite)
  - Futhark `multicore` backend: **93/93**
  - Native Odin CPU provider (no LibTorch, no Futhark): **33/33**
  - Differential provider equivalence (Native Odin vs LibTorch): **30/30**

## 2026-12-17 — Phases E & F: Native Odin provider, provider interchangeability, and Odin-owned differentiation

### Changes made

- `core/native_provider.odin`: implemented pure-Odin CPU reference provider
  (`native_capabilities`, `native_zeros/ones/full/eye/arange/from_*`,
  `native_to_*_slice`, `native_item_*`, `native_clone/to_dtype/reshape/transpose/slice/index_select`,
  `native_binary/scalar_op/unary/matmul/sum_all/mean_all/min_all/max_all/sum_dim/mean_dim/argmax`)
  with zero LibTorch or Futhark dependencies.
- `core/autograd.odin`: implemented Odin-owned reverse-mode differentiation
  (`Grad_Node`, topological backward pass, `create_graph` for higher-order
  derivatives, `retain_graph`, `retain_grad`, `zero_grad`, `clear_grad`,
  `no_grad`, explicit gradient seed validation, and Futhark-accelerated
  differentiable ops `op_futhark_add_result`, `op_futhark_saxpy_result`,
  `op_futhark_row_sum_result`, `op_futhark_matmul_result`).
- Fixed 1-hop reference cycle in `.Exp` and `.Sqrt` backward nodes by saving
  the input tensor instead of the output tensor; verified `registry_live_counts() == (0, 0)`.
- `torch/torch.odin`, `futhark/futhark.odin`: added `Provider` selection
  (`LibTorch`, `Native_CPU`), `set_provider`, `current_provider`, `provider_of`,
  and wired Futhark tensor adapters on `.Native_CPU` tensors into Odin-owned
  differentiation (resolving CI01: `f(x)=(x+x)x` at `x=3` produces `FORWARD=18`,
  `GRAD=12`).
- `tests/native/main.odin`: added standalone pure-Odin reference workload
  (built and executed without LibTorch or Futhark).
- `tests/run.pl`: added `--backend native` execution and differential provider
  equivalence checks (Native Odin vs LibTorch).

### Verified results

- `perl tests/run.pl --backend all`: **5/5 top-level TAP subtests passed**
  (`1..5`: comparator self-tests 13/13, Futhark `c` 93/93, Futhark `multicore`
  93/93, Native Odin CPU provider 33/33, Differential equivalence 30/30).
- `perl tests/investigate_ci.pl`: **5/5 passed** (`CI01`, `CI03`, `CI04`, `CI05`, `CI07`).

## 2026-12-17 — Phase D: Odin-owned tensor identity, semantics, and generation-checked ownership

### Changes made

- `core/core.odin`: created pure-Odin `odintorch:core` package (zero
  LibTorch/Futhark/C++ dependencies) owning `Tensor_Id`/`Storage_Id`
  generation-checked registries, `retain_tensor`/`release_tensor`, and
  centralized semantic validation (`checked_numel`, `compute_c_strides`,
  `broadcast_shapes`, `infer_reshape`, `normalize_axis`, `reduction_shape`,
  `promote_dtypes`, `check_device`).
- `torch/torch.odin`: wired `Tensor` through `core.Tensor_Id` and added
  `retain(t)` so stale/aliased handles are detected and rejected via generation
  checks without dereferencing freed native pointers (CI06).
- `tests/contracts/odin/main.odin`: added stale-alias and `retain` contract
  assertions to `odin_controls`.

### Verified results

- `perl tests/run.pl --backend c`: passed all comparator self-tests (13/13) and
  backend checks (92/92, including `odin_controls` and contract suite 18/18).

## 2026-12-17 — Phase C: Perl-owned TAP verification architecture

### Changes made

- `tests/python/emit_oracle.py`: added PyTorch behavioral oracle serializer
  emitting JSON only (no test selection, comparisons, or pass/fail logic).
- `tests/investigative/oom_inject.c`, `tests/investigative/ci_probe.odin`:
  added child-only `malloc` OOM fault injection (`liboom_inject.so`) and `ci02`
  probe for isolated Futhark containment verification.
- `tests/run.pl`: added Perl TAP (`Test::More`) verification suite supporting
  `--backend all|c|multicore|native` with comparator self-tests (CI07),
  PyTorch oracle comparison, independent analytical math assertions, metamorphic
  invariants, CTest, contract suite, and CI02 OOM fault-injection containment.

### Verified results

- `perl tests/run.pl --backend all`: **3/3 top-level TAP subtests passed**
  (13/13 comparator self-tests, 92/92 on `c`, 92/92 on `multicore`).

## 2026-12-17 — Phase B: Computational integrity stabilization (CI01–CI07)

### Changes made

- **CI07** (`bridge/tests/smoke.c`): updated `check_close` to reject non-finite
  `actual`, `expected`, and `tolerance` values (`!isfinite(...)`).
- **CI03** (`torch/torch.odin`): changed `backward_ex` and `try_backward_ex`
  to accept `gradient: Maybe(Tensor) = nil` so an explicit destroyed gradient
  is validated and rejected rather than treated as an omitted unit gradient.
- **CI05** (`bridge/src/odintorch.cpp`): implemented rank-0 scalar semantics
  for `ot_tensor_sum_dim`, `ot_tensor_mean_dim`, and `ot_tensor_argmax` at
  `dim=0` and `dim=-1` while keeping out-of-range axes rejected.
- **CI01** (`futhark/futhark.odin`): added `reject_tracked` guard so raw
  Futhark tensor adapters explicitly reject tracked (`requires_grad`) inputs
  when grad mode is enabled instead of silently detaching the graph.
- **CI02** (`futhark/futhark.odin`): added disposable subprocess containment
  (`try_vector_add_isolated` via `posix.fork`/`pipe`/`waitpid`) to isolate
  Futhark 0.30.1 unchecked allocations into recoverable Odin errors.

### Verified results

- `./scripts/test.sh`: C smoke test passed; 38/38 PyTorch reference checks passed.
- `tests/contracts/run.sh all`: **18/18 passed, 0 failed, 0 errors** (including
  `smoke_comparator`).

## 2026-12-17 — Phase A: Architectural convergence baseline reproduction

Updated `AGENTS.md` and `DECISIONS.md` (ADR-010–ADR-012) to establish
Odin-owned computational semantics, provider boundaries, Perl verification
authority, and Futhark allocation containment.

### Baseline verification before implementation changes (`main @ e492aa6`)

- `./scripts/test.sh` (Futhark `c`): 38/38 PyTorch reference comparisons passed;
  C ABI smoke test passed.
- `FUTHARK_BACKEND=multicore ./scripts/test.sh`: 38/38 PyTorch reference
  comparisons passed.
- `ctest --test-dir build/cmake --output-on-failure`: 2/2 passed
  (`c_abi_smoke`, `c_finite_comparison`) on both builds.
- `tests/contracts/run.sh all`: 17/18 passed, 1 failed (`smoke_comparator`
  exited 1 due to NaN comparison in `bridge/tests/smoke.c`) on both builds.

### Investigative CI01–CI07 reproduction (`perl tests/investigate_ci.pl`)

- **CI01**: `futhark.vector_add_tensor` + `torch.mul` on `f(x) = (x+x)x` at
  `x=3` produced `FORWARD=18 GRAD=6` instead of `GRAD=12` (silent graph
  detachment).
- **CI02**: Inspected `build/generated/odintorch_kernels.c` and confirmed
  unchecked `malloc`/`calloc`/`realloc` calls and `assert((*out = ...) != NULL)`
  in Futhark 0.30.1 generated code.
- **CI03**: `torch.try_backward_ex(y, destroyed_seed)` silently substituted a
  unit gradient (`ACCEPTED_GRAD=6`) instead of rejecting the destroyed seed.
- **CI04**: `exp(3)` first and second derivatives yielded `20.085536923187668`,
  emitting LibTorch's `create_graph` reference-cycle warning on stderr.
- **CI05**: `torch.sum_dim(scalar, 0)` on a rank-0 tensor panicked with
  `OdinTORCH: scalar tensor has no dimensions`.
- **CI07**: `tests/contracts/run.sh oracle` failed (`smoke_comparator` missed
  the NaN mismatch).

## 2026-12-17 — Independent finite comparison and open smoke failure

Added `bridge/tests/finite_comparison.c` as a separate CTest. It copies F64
values through the bridge and checks exact, within-tolerance and boundary
matches. It rejects a finite mismatch, NaN and both signed infinities.
In a temporary copy, using the original smoke comparison caused the new
test to fail at the NaN input (index 4).

Results on the default CPU build:

- `./scripts/test.sh` passed the C smoke test, Odin suite and all 38 exact
  PyTorch comparisons.
- `ctest --test-dir build/cmake --output-on-failure` passed both
  `c_abi_smoke` and `c_finite_comparison`.
- **Open failure** — `tests/contracts/run.sh all` exited 1 with 17 passes,
  one failure (`smoke_comparator`) and zero errors. The oracle expected two
  deliberate rejections and counted one. In `bridge/tests/smoke.c`,
  `fabs(actual - expected) > tolerance` is false for NaN, so the helper
  misses the second mismatch. The original tests and runners retain their
  pre-change checksums.

## 2026-12-17 — Scalar conversion and autograd contracts

The supplied contract suite initially reported 9 passes and 9 failures per
CPU backend. The bridge now checks finite values and the signed 64-bit
conversion range before casting. It rejects mismatched gradient shapes
before backward and rejects disabling gradients on a non-leaf. The new
`ot_tensor_clear_grad` and Odin `clear_grad` release the stored reference
without invalidating separately owned derivative handles.

- Ran `./scripts/test.sh` and `FUTHARK_BACKEND=multicore ./scripts/test.sh`,
  each followed by `tests/contracts/run.sh all`. Both baseline suites passed
  with 38 exact reference comparisons. All 16 native contracts and the
  Odin controls passed on both builds.
- Both contract runs exited 1 with 17 passes, one failure and no runtime
  errors. The standalone `smoke_comparator` includes the private helper
  from `bridge/tests/smoke.c`. Its comparison accepts NaN. In a temporary
  copy, rejecting any difference that fails the within-tolerance check
  passed both the comparator oracle and C smoke test. All repository tests
  and runners retained their original checksums.
- The C smoke test and all 16 native contracts passed with the bridge and
  C callers compiled using GCC `-fsanitize=address,leak,float-cast-overflow`
  and leak detection enabled. A temporary Odin caller also verified the
  first and second derivatives of x³ at x = 3 (27 and 18) with LeakSanitizer
  preloaded. LibTorch emitted its standard `create_graph` cycle warning.
  The checks cleared gradient references and reported no leaks.

## 2026-12-17 — CPU baseline cleanup and ownership checks

The pre-change default run passed 38 PyTorch cases. Earlier entries describe
the suite as it existed on each date.

- Consolidated input validation and typed copies in Odin. Checked allocator
  results for tensor data, shapes, recoverable errors and Futhark outputs.
  Matrix operations now check byte sizes before multiplying dimensions.
- The bridge borrows shape dimensions during each call and uses a static
  diagnostic if it cannot store an exception message. ABI version 1 and
  the public Odin signatures are unchanged.
- Updated the documentation for both CPU backends, allocation and release,
  retained gradients, recoverable errors and the current operation set.

Validated on Debian 13 x86-64 with GCC 14.2, Clang 19.1.7, CMake 4.5.1,
Odin dev-2026-12 (`nightly:709b1cf`), Futhark 0.30.1, Python 3.12 and the
LibTorch libraries bundled with PyTorch 2.7.1+cpu (C++11 ABI).

1. `FUTHARK_BACKEND=multicore ./scripts/test.sh` and `./scripts/test.sh`
   passed the C smoke test, Odin suite and all 38 reference comparisons.
   Both runs had zero maximum absolute float error. The default backend
   emitted identical `RESULT` records before and after the cleanup.
2. The bridge and C smoke executable built with `-fsanitize=address,leak
   -fno-omit-frame-pointer` for C and C++. The smoke run with
   `ASAN_OPTIONS=detect_leaks=1` reported no errors. The default Odin binary
   ran with GCC's `liblsan.so` preloaded and reported no leaks. The prebuilt
   LibTorch libraries were not rebuilt with sanitizers.
3. The README example produced loss 30 and gradient `[2, 4, 6, 8]`.
   A separate temporary program checked zero-width row sums, a 2×0 by 0×3
   product, empty tensor copies, short scalar input and shape overflow.
   An oversized matrix output triggered the expected size-check panic.
4. With a 128-byte Odin arena, a 512-element F64 copy returned a
   recoverable allocation error. With Odin's nil allocator, shape, data,
   Futhark output and error-string allocation each triggered the intended
   panic. These checks ran outside the repository. Tests and test scripts
   stayed unchanged.

GPU execution, higher-order derivatives and native out-of-memory handling
remain unverified.

## 2026-12-16 — Futhark multicore CPU backend support

### Changes made

- `scripts/build.sh`: added `FUTHARK_BACKEND` (`c` or `multicore`, default `c`),
  linking `multicore` with `-lm -lpthread` and rejecting unknown backends.
- `README.md`: documented `FUTHARK_BACKEND=multicore`.

### Verified test results (2026-12-16)

Run: `FUTHARK_BACKEND=multicore ./scripts/test.sh` (exit status 0).

- **C ABI smoke test**: `C ABI smoke test passed (LibTorch 2.7.1, ABI 1)`.
- **Odin tests**: `ODIN_TESTS_PASSED` (`CPU=true CUDA=false ROCm=false`).
- **PyTorch reference comparison**: `ALL_REFERENCE_CHECKS_PASSED: 38 cases, worst float abs error 0.000e+00 (all compared values exact)`.

## 2026-12-16 — Recoverable Odin error API and ASan/LSan verification

### Changes made

- `torch/torch.odin`: added non-panicking recoverable wrappers (`try_zeros`,
  `try_from_slice_f64`, `try_reshape`, `try_slice`, `try_to_device`,
  `try_matmul`, `try_backward_ex`, `try_to_f64_slice`) returning heap-allocated
  error strings on failure (free with `delete(err)`) or `""` on success.
- `tests/odin/main.odin`: added `test_recoverable_errors` covering ROCm
  rejection, shape/step/numel errors, double-backward without `retain_graph`,
  zero-value `Tensor` handling, and successful `try_*` paths.

### Verified test results (2026-12-16)

1. `./scripts/test.sh` (exit status 0):
   - **C ABI smoke test**: `C ABI smoke test passed (LibTorch 2.7.1, ABI 1)`.
   - **Odin tests**: `ODIN_TESTS_PASSED` (`CPU=true CUDA=false ROCm=false`).
   - **PyTorch reference comparison**: `ALL_REFERENCE_CHECKS_PASSED: 38 cases, worst float abs error 0.000e+00 (all compared values exact)`.
2. **Sanitizer checks**:
   - `odintorch_c_smoke` compiled with `-fsanitize=address,leak` and run with
     `ASAN_OPTIONS=detect_leaks=1`: passed with 0 leaks and 0 memory errors.
   - `odintorch_odin_tests` linked with `-fsanitize=leak`: passed with 0 leaks.

## 2026-12-16 — Autograd extensions: no_grad, retain_graph, and non-leaf retain_grad

### Changes made

- `bridge/include/odintorch.h`, `bridge/src/odintorch.cpp`, `torch/c.odin`,
  `torch/torch.odin`: added `ot_grad_enabled` / `grad_enabled`,
  `ot_set_grad_enabled` / `set_grad_enabled` + `begin_no_grad`/`end_no_grad`,
  `ot_tensor_retain_grad` / `retain_grad`, and `ot_tensor_backward_ex` /
  `backward_ex` (`retain_graph`, `create_graph`). Updated `ot_tensor_has_grad`
  and `ot_tensor_grad` to expose gradients on non-leaf tensors marked with
  `retain_grad()`.
- `bridge/tests/smoke.c`: verified that a second `backward` without
  `retain_graph` fails cleanly and sets `ot_last_error()`.
- `tests/odin/main.odin`, `tests/python/check_reference.py`: added
  `test_autograd_extensions` covering `no_grad` tracking/restoration,
  `retain_graph` accumulation, non-leaf `retain_grad`, `zero_grad` buffer
  retention, and lifetime cleanup (`ag5_retain_leaf_grad`,
  `ag5_retain_nonleaf_grad`).

### Verified test results (2026-12-16)

Run: `./scripts/test.sh` (exit status 0).

- **C ABI smoke test**: `C ABI smoke test passed (LibTorch 2.7.1, ABI 1)`.
- **Odin tests**: `ODIN_TESTS_PASSED` (`CPU=true CUDA=false ROCm=false`).
- **PyTorch reference comparison**: `ALL_REFERENCE_CHECKS_PASSED: 38 cases, worst float abs error 0.000e+00 (all compared values exact)`.

## 2026-12-16 — Futhark 2-D kernels and tensor adapters

### Changes made

- `kernels/vector_ops.fut`: added 2-D F32 entry points `row_sum` and
  `matmul_f32`.
- `futhark/futhark.odin`: bound `futhark_{new,free,values}_f32_2d`,
  `futhark_entry_row_sum`, and `futhark_entry_matmul_f32`; added slice
  wrappers (`row_sum_2d`, `matmul_2d`) and explicit-copy tensor adapters
  (`row_sum_tensor`, `matmul_tensor`).
- `tests/odin/main.odin`, `tests/python/check_reference.py`: added 4 new
  numerical cases (`futhark_row_sum`, `futhark_matmul_2d`,
  `futhark_row_sum_tensor`, `futhark_matmul_tensor`).

### Verified test results (2026-12-16)

Run: `./scripts/test.sh` (exit status 0).

- **C ABI smoke test**: `C ABI smoke test passed (LibTorch 2.7.1, ABI 1)`.
- **Odin tests**: `ODIN_TESTS_PASSED` (`CPU=true CUDA=false ROCm=false`).
- **PyTorch reference comparison**: `ALL_REFERENCE_CHECKS_PASSED: 36 cases, worst float abs error 0.000e+00 (all compared values exact)`.

## 2026-12-16 — CPU reductions, indexing, and I32 creation slice

### Changes made

- `bridge/include/odintorch.h`, `bridge/src/odintorch.cpp`, `torch/c.odin`,
  `torch/torch.odin`: added `ot_tensor_from_i32` / `from_slice_i32`,
  `ot_tensor_mean_dim` / `mean_dim`, `ot_tensor_min_all` / `min_all`,
  `ot_tensor_max_all` / `max_all`, `ot_tensor_argmax` / `argmax`,
  `ot_tensor_slice` / `slice`, and `ot_tensor_index_select` / `index_select`.
- `tests/odin/main.odin`, `tests/python/check_reference.py`: added 7 new
  numerical cases (`from_i32`, `min_all`, `max_all`, `mean_dim`, `argmax_dim1`,
  `slice_step2`, `index_select_cols`).

### Verified test results (2026-12-16)

Run: `./scripts/test.sh` (exit status 0).

- **C ABI smoke test**: `C ABI smoke test passed (LibTorch 2.7.1, ABI 1)`.
- **Odin tests**: `ODIN_TESTS_PASSED` (`CPU=true CUDA=false ROCm=false`).
- **PyTorch reference comparison**: `ALL_REFERENCE_CHECKS_PASSED: 32 cases, worst float abs error 0.000e+00 (all compared values exact)`.

## 2026-12-16 — Baseline bug fixes and test coverage expansion

### Environment used

- Debian GNU/Linux 12 (bookworm), x86_64, no GPU attached.
- LibTorch **2.7.1+cpu**, cxx11 ABI (`libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip`).
- PyTorch **2.7.1+cpu** (Python 3.11 virtual environment).
- Odin **dev-2026-12**, Futhark **0.30.1**, GCC **12.2.0**, Clang **14.0**, CMake **3.25.1**.

### Changes made

- `bridge/src/odintorch.cpp`: removed `ot_clear_error()` from `ot_tensor_free`
  so freeing handles during error cleanup preserves `ot_last_error()`.
- `tests/odin/main.odin`, `README.md`: bound and destroyed intermediate
  `mul_scalar`/`mul` tensor handles to eliminate handle leaks.
- `bridge/tests/smoke.c`: added a check that `ot_tensor_free` preserves a
  pending `ot_last_error()`.
- `tests/odin/main.odin`, `tests/python/check_reference.py`: added numerical
  and semantic coverage for `sub_scalar`/`div_scalar` (`scalar_sub_div`),
  `sum_dim` with negative `dim` and `keepdim=true` (`sum_dim_keepdim`), `I32`
  conversion and `to_i32_slice` (`cast_i32`), `futhark.saxpy_tensor`, and empty
  (`n == 0`) Futhark slice and tensor inputs.

### Verified test results (2026-12-16)

Run: `./scripts/test.sh` (exit status 0).

- **C ABI smoke test**: `C ABI smoke test passed (LibTorch 2.7.1, ABI 1)`.
- **Odin tests**: `ODIN_TESTS_PASSED` (`CPU=true CUDA=false ROCm=false`).
- **PyTorch reference comparison**: `ALL_REFERENCE_CHECKS_PASSED: 25 cases, worst float abs error 0.000e+00 (all compared values exact)`.

## 2026-12-15 — CPU baseline established

### Environment used

- Ubuntu 24.04.5 LTS, x86_64, 2 vCPU, no GPU exposed.
- LibTorch **2.7.1+cpu**, cxx11 ABI, extracted from
  `libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip`.
- PyTorch **2.7.1+cpu** (Python 3.12 virtual environment; NumPy was not
  installed, which produces a harmless PyTorch warning during import).
- Odin **dev-2026-12-nightly:709b1cf**.
- Futhark **0.30.1** (git `050a824084c6dd6e97119415dcacefcf249f997e`).
- GCC **13.3.0** for the bridge/generated Futhark C; Clang **18.1.3** for
  Odin's assembler/linker step; CMake **4.5.1**; Ninja from the Python CMake
  tool environment.

Setup notes for future reproduction: Odin on Linux invokes `clang` to assemble
and link, so `clang` must be on `PATH` even when the bridge uses GCC. LibTorch's
CMake package adds `-D_GLIBCXX_USE_CXX11_ABI=1`; keep LibTorch and the bridge
compiler ABI aligned. Do not assume prebuilt LibTorch "latest" equals the
pinned 2.7.1 artifact; verify the download.

### Step 1: LibTorch C ABI investigation

Probed LibTorch 2.7.1+cpu headers and shared libraries:

- `libtorch_cpu.so` is about 426 MiB; `libtorch.so` is an 8 KiB forwarding
  library; `libc10.so` is about 1.4 MiB.
- Exported defined text symbols in `libtorch_cpu.so`: about 18,900 mangled
  `_ZN2at...` symbols. `nm -D` found zero legacy `TH*Tensor_*` C symbols; no
  `THTensor*.h` API headers are shipped in the include tree.
- The AOTInductor C shim is present:
  - `torch/csrc/inductor/aoti_torch/c/shim.h`: 143 `AOTI_TORCH_EXPORT`
    declarations; it documents itself as a stable C API for certain ATen
    functionality used by AOTInductor compiled models.
  - Generated CPU header: 133 exports; generated CUDA header: 140 exports.
  - `libtorch_cpu.so` exports 278 `aoti_torch_*` symbols (128 non-`cpu_`
    symbols).
  - The shim uses opaque `AtenTensorHandle`, explicit `AOTITorchError` returns
    and no exceptions. Autograd coverage is limited: `aoti_torch_grad_mode_*`
    plus specific low-level backward ops in the generated header, not a general
    `backward()`/leaf `.grad()` API.
- General LibTorch capability is C++: factories, ATen ops, `torch::autograd`.
  The bridge uses those C++ APIs and owns the C ABI (`bridge/include/odintorch.h`,
  ABI version 1).

Conclusion recorded in ADR-001: hand-write a minimal C ABI bridge rather than
bind mangled C++ symbols or use the AOTInductor shim as a general API.

### Step 2: Bridge and Odin package implemented

- `bridge/include/odintorch.h`: opaque `ot_tensor`; dtype ids F32/F64/I64/I32;
  device kinds CPU/CUDA/ROCM; creation, metadata, scalar/copy access, layout,
  math, reductions, autograd and destruction functions; thread-local error text.
- `bridge/src/odintorch.cpp`: C++17 LibTorch bridge. Catches `c10::Error`,
  `std::exception` and unknown exceptions at every C entry point. Validates
  null handles, shapes, rank (max 64), buffer sizes, device indices and scalar
  preconditions. Rejects CUDA/ROCm requests with explicit errors in this
  CPU-only build.
- `torch/c.odin` + `torch/torch.odin`: Odin-native API with explicit `Tensor`
  handles, `destroy(&t)`, panicking wrappers for native errors, typed slice
  copies and the tested operation set.
- `bridge/tests/smoke.c`: pure C consumer covering creation, metadata, copying,
  autograd (`4*x` gradient), ROCm rejection, and an intentional undersized
  buffer error that sets `ot_last_error()`.

### Step 3: Futhark integration implemented

- `kernels/vector_ops.fut` defines `vector_add` and `saxpy` over 1-D `f32`.
- Build generates `build/generated/odintorch_kernels.{c,h}` with
  `futhark c --library` and compiles `build/lib/libodintorch_kernels.so`.
- `futhark/futhark.odin` binds the generated context, 1-D array, sync, values
  and entry functions and provides slice and tensor adapters. Adapters copy
  data explicitly in both directions.

### Failed experiment and fix: Futhark config lifetime

First full run failed after the 18 non-Futhark RESULT lines:

```
build/generated/odintorch_kernels.c:4217:
futhark_context_config_free: Assertion `!cfg->in_use' failed.
```

Cause: the first binding called `futhark_context_config_free` immediately after
`futhark_context_new`. In generated Futhark 0.30.1 code, `futhark_context_new`
sets `cfg->in_use = 1` and keeps `ctx->cfg`; `futhark_context_config_free`
asserts `!cfg->in_use`; only `futhark_context_free` clears it. Fix: `Context`
now stores both handles and frees the context first, then the config. Re-ran
the full suite successfully.

### Reproduction commands

With a shell where `LIBTORCH_ROOT`, `ODIN`, `FUTHARK`, `CMAKE`, `PYTHON`,
`CC` and a linker-visible `clang` are available:

```bash
./scripts/test.sh
```

The Odin test binary and scripts are built with RPATHs pointing at
`build/lib` and `$LIBTORCH_ROOT/lib`; no `LD_LIBRARY_PATH` was set for the test
run.

### Verified test results (2026-12-15)

Run: `./scripts/test.sh` (exit status 0).

1. **C ABI smoke test**:
   `C ABI smoke test passed (LibTorch 2.7.1, ABI 1)`.
2. **Odin semantic/autograd/Futhark tests**:
   `ODIN_TESTS_PASSED` after device checks reported
   `CPU=true CUDA=false ROCm=false`.
3. **PyTorch reference comparison**:
   `PyTorch 2.7.1+cpu: checking 21 numerical cases` followed by
   `ALL_REFERENCE_CHECKS_PASSED`.

Per-case comparison (all 21 passed; float maximum absolute error observed was
0.000e+00; F32 tolerance `1e-5`, F64 tolerance `1e-10`; integer exact):

| Case | Dtype | Result |
| --- | --- | --- |
| `expr` | f32 | exact, shape (2, 3) |
| `unary_f64` | f64 | exact, shape (4,) |
| `matmul_reshape` | f64 | exact, shape (4,) |
| `transpose` | f64 | exact, shape (3, 2) |
| `sum_all` | f64 | exact, shape () |
| `mean_all` | f64 | exact, shape () |
| `sum_dim` | f64 | exact, shape (2,) |
| `cast_f64` | f64 | exact, shape (3,) |
| `int_sum` | i64 | exact, shape () |
| `ag_loss` | f64 | exact, shape () |
| `ag_grad_x` | f64 | exact, shape (3,) |
| `ag_grad_y` | f64 | exact, shape (3,) |
| `ag2_loss` | f64 | exact, shape () |
| `ag2_grad_a` | f64 | exact, shape (2, 3) |
| `ag2_grad_b` | f64 | exact, shape (3, 2) |
| `ag3_grad` | f64 | exact, shape (3,) (vector-Jacobian product) |
| `ag4_grad` | f64 | exact, shape (2,) (two accumulated backward calls) |
| `ag4_zeroed` | f64 | exact, shape (2,) (after `zero_grad`) |
| `futhark_vector_add` | f32 | exact, shape (8,) |
| `futhark_saxpy` | f32 | exact, shape (8,) |
| `futhark_vector_add_tensor` | f32 | exact, shape (8,) |

Earlier checker iteration note: the first checker compared values without
shapes and reported 9 shape-related failures for cases where values matched
but the RESULT line omitted shape metadata. Fixed by adding rank/dims to every
RESULT line and validating shape/dtype/count in the checker (ADR-007). All
cases then passed.

### Current limitations and unverified areas

- No AMD GPU or ROCm LibTorch build in this environment. ROCm/HIP execution
  was not attempted beyond confirming that a ROCm device request fails cleanly.
  CUDA is equally untested. `Device_Kind.ROCM` is only an ABI placeholder here.
- No GPU memory sharing, streams or synchronization support.
- No zero-copy paths; every boundary copies.
- Only F32/F64/I64/I32 dtypes; no Bool, half/bfloat16, complex or 8-bit types.
- Only the operations declared in `bridge/include/odintorch.h`; not full
  ATen/LibTorch coverage.
- Autograd baseline lacks retain-graph/create-graph/higher-order options, a
  no-grad guard, and non-leaf retained gradients.
- Futhark integration is only 1-D F32 with two kernels on the C backend; no
  empty-input test, GPU backend, or multidim array coverage.
- Tests are a finite hard-coded suite, not fuzzing or exhaustive error-path
  testing; no sanitizer/leak run was performed.
- The dev environment used locally extracted toolchains; `scripts/build.sh`
  does not download dependencies.

### Next entry should record

Any change to the operator set, fixes to the test suite, a verified ROCm/CUDA
run (including hardware, driver, ROCm, LibTorch and PyTorch versions and test
outputs), and all new limitations.
