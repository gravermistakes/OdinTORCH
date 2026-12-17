# AGENTS.md — working context for OdinTORCH

Read this file first. It is a persistent handoff across independent coding
sessions. Keep it, `ARCHITECTURE.md`, `ROADMAP.md`, `DECISIONS.md` and
`DEVELOPMENT_LOG.md` aligned whenever code or verified facts change.

## Canonical project identity

OdinTORCH is an open-source, Odin-native computational framework for
general-purpose mathematical and scientific computing.

It is not principally:

- An Odin binding to LibTorch.
- A replication of PyTorch's internal architecture.
- A neural network framework restricted to deep learning.
- A collection of unrelated foreign-function interfaces.
- An implementation of CORV-US or OCTOP-US.

OdinTORCH establishes its own computational semantics and uses external
computational libraries as acceleration providers. PyTorch compatibility is an
important behavioral objective, but PyTorch does not possess exclusive
authority over mathematical correctness or OdinTORCH's internal architecture.

## Canonical distribution of responsibility

| Responsibility | Owner |
| --- | --- |
| Public computational API | Odin |
| Tensor identity, shape, rank, broadcasting | Odin |
| Dtype semantics and promotion | Odin |
| Layout and stride semantics | Odin |
| Memory ownership policy and allocation lifecycle | Odin (via explicit provider contracts) |
| Device semantics, execution, and backend selection | Odin |
| Compound mathematical algorithms | Odin |
| Differentiation graph, accumulation, and lifetime | Odin |
| Primitive computational acceleration | Replaceable providers |
| Parallel array kernels | Futhark provider |
| ATen and LibTorch primitives | LibTorch provider |
| Verification orchestration and mathematical assertions | Perl |
| Behavioral reference oracle | PyTorch (invoked by Python for oracle serialization only) |
| Independent mathematical reference | Perl and analytical fixtures |

## Mandatory rules

1. Computational semantics originate in Odin.
2. New mathematical operations must be implemented through Odin-owned semantics
   and existing computational primitives wherever appropriate.
3. New C++ bindings require a demonstrated need for additional backend
   capabilities.
4. C++ is an interoperability and acceleration boundary, not the default
   implementation language.
5. Futhark supplies compiled computational kernels rather than an independent,
   disconnected tensor framework.
6. Perl is the primary verification language and test authority.
7. Python may be used to invoke PyTorch as an external oracle. It must not own
   OdinTORCH's verification assertions or orchestration.
8. Mathematical correctness must be independently verified rather than inferred
   solely from agreement with PyTorch.
9. Unsupported operations and backend capabilities must fail explicitly.
10. No implicit CPU fallback for requested GPU execution.
11. No silent detachment of differentiation graphs.
12. Preserve Odin's explicit memory management and data-oriented conventions.
13. Commit and push independently recoverable development milestones.
14. Documentation must distinguish implemented, verified, experimental, and
    proposed capabilities.

## Current verified state (2026-12-17)

Tested environment: Linux x86-64, no GPU attached. Toolchain: LibTorch and
PyTorch 2.7.1+cpu (C++11 ABI), Odin `dev-2026-12`, Futhark 0.30.1, CMake,
GCC, Clang, Perl 5.36.

The architectural convergence work merged from `main` (through Raccoon's
`44e305b`) is implemented and verified in seven areas:

- **Unified differentiation:** Odin owns differentiation semantics for
  `Native_CPU` and `LibTorch`; LibTorch creates tensors without autograd state
  and implements only primitive operations beneath `core/provider.odin`.
- **Public API parity:** every public metadata, creation, layout, math,
  autograd and recoverable operation dispatches through the active provider's
  core primitives. Extended backward operations, explicit seeds and gradient
  lifecycle run on both providers.
- **Semantic ownership:** shape, dtype, layout, broadcasting and device
  semantics are validated and recorded in Odin before provider execution;
  registered contract metadata and independently inspected actual provider
  output (`Actual_Output_Metadata`) are both checked against Odin-owned
  expectations. Provider metadata is verification input only.
- **Native integer exactness:** Native_CPU has dtype-specific integer paths for
  binary/unary arithmetic, matmul, reductions, comparisons and index_select,
  preserving exact I64 values above 2^53 and two's-complement wrapping
  overflow; no f64 round-trip on those paths.
- **Registry stability:** chunked heap storage with chunk-pointer array, free
  lists and generations keeps entry pointers stable across growth; small
  initial capacities and `Tracking_Allocator` memory diagnostics are verified.
- **Futhark containment:** all four kernels and all four tensor adapters run
  in the independently spawned `odintorch_futhark_worker` executable with
  bounded non-blocking IPC, monotonic deadlines, checked waitpid/kill/reap and
  deterministic cleanup; no in-process fork. `try_*` returns contained errors
  and normal wrappers panic with them.
- **Verification integrity:** `tests/run.pl` uses independently specified
  38-entry oracle and 30-entry native observation inventories and rejects
  malformed, duplicate, missing or unexpected results. `Observations.pm`
  lexically validates numeric tokens before conversion and owns exact
  canonical-string integer comparison; `tests/adversarial/run.pl` covers
  OT-001..OT-005, kernel dispatch, scalar promotion, shutdown cleanup and
  worker transmission isolation.
- **Provider abstraction:** storage capabilities (`Storage_Capabilities`) are
  separate from computational kernel capabilities (`Kernel_Capabilities`), and
  `Kernel_Provider_Ops` now executes raw-byte `Kernel_Request`s returning owned
  `Kernel_Result`s through validated `core.kernel_dispatch`. Futhark executes
  beneath this contract; the independent `providers/minimal_kernel` provider
  demonstrates kernel-only F32 `Vector_Add` without storage. Generic Odin
  `op_kernel_*` operations create outputs through tensor providers and attach
  Odin-owned gradients.
- **Integer scalar promotion:** `add_scalar_i64`/`sub_scalar_i64`/
  `mul_scalar_i64` preserve tensor dtype with wrapping integer arithmetic
  (I32 scalar truncation, exact I64) and floating scalar conversion for float
  tensors; Native_CPU and LibTorch must match independently specified values.
- **Documentation accuracy:** `README.md`, `ARCHITECTURE.md`, `DECISIONS.md`,
  `ROADMAP.md`, `AGENTS.md` and `DEVELOPMENT_LOG.md` describe the implemented
  behavior and verified results.

Verified entry points:

- `perl tests/run.pl --backend all` — full TAP suite, including comparator
  self-tests, inventories, Futhark `c` and `multicore`, native provider,
  differential equivalence and convergence regression subtest.
- `perl tests/convergence/run.pl` — focused requirements 1–7 suite.

## Build and checks

Example tool paths for the scripts (only `LIBTORCH_ROOT` is required if other
tools are on `PATH` and `python3` has PyTorch installed):

```bash
export LIBTORCH_ROOT=/path/to/libtorch
export ODIN=/path/to/odin
export FUTHARK=/path/to/futhark
export PYTHON=/path/to/python-with-torch
./scripts/test.sh
FUTHARK_BACKEND=multicore ./scripts/test.sh
tests/contracts/run.sh all
```

The primary verification entry points are:

```bash
perl tests/run.pl --backend all
perl tests/convergence/run.pl
```

## Conventions and pitfalls

- **ABI**: LibTorch exports C++ symbols, not a stable general C tensor ABI
  (ADR-001). Never bind directly to mangled `_ZN2at` symbols from Odin.
- **No GPU fallback**: Never silently create a CPU tensor for a GPU request.
  GPU execution (ROCm/HIP, CUDA) remains unverified and blocked on hardware.
- **Futhark 0.30.1 lifetime**: `futhark_context_new` marks `cfg->in_use = 1`;
  free the context before the config. Always call `futhark_context_sync` before
  reading outputs.
- **Futhark containment**: do not reintroduce in-process `fork`; run kernels in
  `build/bin/odintorch_futhark_worker` via `posix_spawn` with bounded deadline
  (`OT_FUTHARK_TIMEOUT_MS`), checked `waitpid`, kill/reap on timeout and closed
  pipes. Worker fault shims detect `OT_FUTHARK_WORKER_PROCESS=1`.
- **Registry**: never replace chunked stable storage with a flat dynamic array
  plus reserve; entry pointers must survive growth. `registry_shutdown` must
  release remaining live tensors/graph references and orphan storages before
  freeing chunks, and generation serials must survive reinitialization so
  stale handles are rejected. Futhark worker execution must keep SIGPIPE
  ignored and all worker pipe FDs close-on-exec.
- **Observations**: never coerce tokens with `0 + $_` before lexical validation;
  integer observations must compare as exact canonical decimal strings.
- **Odin keywords**: `cast` is a keyword; do not use it as a variable name.
- **Keep the log honest**: Record reproduced failures, failed experiments, and
  exact test counts in `DEVELOPMENT_LOG.md`.
