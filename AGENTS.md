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

## Baseline state (main @ e492aa6, 2026-12-17)

Tested environment: Linux x86-64, no GPU attached. Toolchain: LibTorch and
PyTorch 2.7.1+cpu (C++11 ABI), Odin `dev-2026-12`, Futhark 0.30.1, CMake,
GCC, Clang, Perl 5.36.

Baseline verification before architectural convergence:

- Numerical comparisons: 38/38 on both Futhark `c` and `multicore` backends.
- CTest: 2/2 (`c_abi_smoke`, `c_finite_comparison`).
- Contract suite (`tests/contracts/run.sh all`): 17/18 (`smoke_comparator`
  fails on NaN comparison in `bridge/tests/smoke.c`).
- Architectural convergence in progress on `raccoon/next-cpu-slice` to establish
  Odin-owned tensor identity, generation-checked ownership, provider
  interchangeability (including a pure Odin CPU reference provider),
  Odin-owned reverse-mode differentiation, Perl-owned TAP verification, and
  fixes for CI01–CI07.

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

Once the Perl verification suite is in place, the primary entry point is:

```bash
perl tests/run.pl --backend all
```

## Conventions and pitfalls

- **ABI**: LibTorch exports C++ symbols, not a stable general C tensor ABI
  (ADR-001). Never bind directly to mangled `_ZN2at` symbols from Odin.
- **No GPU fallback**: Never silently create a CPU tensor for a GPU request.
  GPU execution (ROCm/HIP, CUDA) remains unverified and blocked on hardware.
- **Futhark 0.30.1 lifetime**: `futhark_context_new` marks `cfg->in_use = 1`;
  free the context before the config. Always call `futhark_context_sync` before
  reading outputs.
- **Odin keywords**: `cast` is a keyword; do not use it as a variable name.
- **Keep the log honest**: Record reproduced failures, failed experiments, and
  exact test counts in `DEVELOPMENT_LOG.md`.
