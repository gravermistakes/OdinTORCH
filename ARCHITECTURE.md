# OdinTORCH Architecture

This document describes the implemented Odin-owned CPU architecture. Anything
marked unverified (such as GPU execution) is not a supported path.

## Layering

```
Odin user code
   |
   +-- odintorch:core    (Tensor_Id/Storage_Id, generation-checked ownership,
   |                      Odin-owned semantic validation and primitives,
   |                      provider registry, storage/kernel capability split,
   |                      Provider_Ops contract and actual-output verification,
   |                      Odin-owned differentiation across all providers)
   |       |
   |       +-- core/provider.odin     (Exec_Request, Provider_Ops, storage and
   |       |                         kernel capabilities, kernel-only registry,
   |       |                         Actual_Output_Metadata verification)
   |       +-- core/ops.odin          (semantic primitives and creation/copy helpers)
   |       +-- core/native_provider.odin (pure-Odin Native_CPU provider)
   |       +-- core/autograd.odin     (forward graph nodes, reverse-mode backward)
   |
   +-- odintorch:torch   (Public API; LibTorch / Native_CPU provider selection)
   |       |
   |       +-- torch/libtorch_provider.odin (primitive calls only; no public
   |       |                                autograd or metadata delegation)
   |       +-- foreign ABI: bridge/include/odintorch.h -> libodintorch.so
   |
   +-- odintorch:futhark (Context, Futhark c/multicore kernels registered as a
                          kernel-only provider, independently spawned worker
                          containment with bounded deadlines on all supported
                          paths, Odin-tracked tensor adapters for every provider)
   +-- futhark/worker (standalone odintorch_futhark_worker executable; never
                      forked from a multithreaded parent)
```

Odin owns public tensor identity, shape/rank/stride/dtype/device validation,
broadcasting, layout and device policy, generation-checked lifetime management,
provider selection, and the Odin-owned differentiation graph
(`core/core.odin`, `core/provider.odin`, `core/ops.odin`,
`core/native_provider.odin`, `core/autograd.odin`). LibTorch and Futhark are
acceleration providers behind explicit boundaries and the common provider
execution contract. Public LibTorch operations create tensors without
LibTorch autograd state and route metadata, validation, graph building and
gradient lifecycle through Odin. Verification orchestration and mathematical
assertions live in Perl (`tests/run.pl` and `tests/convergence/run.pl`), with
Python (`tests/python/emit_oracle.py`) restricted to PyTorch behavioral oracle
serialization.

## Why a bridge exists

LibTorch 2.7.1+cpu was inspected before designing the interface. Measurements:

- `libtorch_cpu.so` exports about 18,900 mangled `_ZN2at...` text symbols and
  278 `aoti_torch_*` C symbols.
- There is no general C tensor header (no `THTensor*.h` shipped in the include
  tree) and no exported legacy `TH*Tensor_*` C symbols.
- The `aoti_torch_*` C API is the AOTInductor stable shim
  (`include/torch/csrc/inductor/aoti_torch/c/shim.h` plus
  `generated/c_shim_cpu.h`). `shim.h` declares 143 exports; the generated CPU
  header declares 133 more; `c_shim_cuda.h` declares 140 more. It exposes
  selected ATen operations and tensor/error management for AOTInductor compiled
  models, not a general LibTorch API. It has explicit error codes and no
  exceptions, but its autograd support is limited to grad mode and selected
  low-level backward ops, not general `backward()`/leaf `grad()` management.
  It also does not give a stable C++ ABI for all ATen functionality.
- The C++ API (`torch::Tensor`, `at::` functions, `torch::autograd`) is rich
  and is what LibTorch is designed to expose, but it has C++ ABI/name-mangling
  coupling, C++ exception semantics, and C++ types in signatures.

The bridge is therefore intentionally small and hand-written:

- Stable C signatures (opaque pointers, fixed-width integers, doubles, bools).
- All C++ exceptions are caught at the `extern "C"` boundary and converted to a
  thread-local error string.
- C++ ownership (`torch::Tensor` reference counting) is hidden behind an owned
  heap wrapper `struct ot_tensor`.
- Odin can evolve without depending on C++ compiler or standard-library ABI
  details beyond the LibTorch shared library itself.

The AOTInductor C shim was not adopted as the Odin-facing ABI. It is aimed at
generated inference models, its op/signature set is generated for that purpose,
and it is not a general scientific-computing or training interface. This may
be revisited if a stable C shim later covers the needed general API.

## Ownership and handle model

Odin's registry owns public `Tensor_Id`/`Storage_Id` identity with generation
checks and reference counts. Entries live in fixed-size heap-allocated chunks
(`Tensor_Chunk`/`Storage_Chunk`) referenced by a dynamic array of chunk
pointers; growing the registry adds chunks and never moves existing entries,
so pointers returned by `get_tensor`/`get_storage` stay valid across growth
until their own slot is released. Dead slots are reused through free lists
with generation increments. `registry_configure_initial_capacities` selects
deliberately small chunk capacities before first use for stress verification,
`registry_memory_stats` reports chunk/entry counts and allocated bytes, and
`registry_shutdown` releases every remaining live tensor (consuming graph-held
references and unlinking nodes), releases orphan storages, and then frees all
chunks. Generation serials are monotonic and survive shutdown/configuration
resets, so stale handles from an earlier registry epoch are rejected after
reinitialization even when slot indices are reused. A provider storage may hold an opaque LibTorch
wrapper: a heap-allocated `ot_tensor` containing one reference-counted
`torch::Tensor`. Each provider tensor result, including a gradient created
through Odin's graph, gets its own wrapper. Operations borrow input handles.
The following lifetimes are distinct.

- **Public wrapper.** Call `torch.destroy(&t)` for each owned result. This
  releases the Odin registry reference and clears that variable; stale or
  aliased IDs are rejected by generation checks. Assignment copies the ID
  without acquiring a reference. Never use or destroy an alias after release.
- **Storage.** Views such as transpose and slice can share Odin storage
  metadata. `reshape` and `contiguous` may reuse storage; `contiguous`
  preserves a nonzero offset when the input is already contiguous and compacts
  non-contiguous inputs to offset zero. `detach` shares storage but disconnects
  the result from the graph. `clone` copies the data into compact offset-zero
  storage; `to_dtype` likewise produces compact offset-zero contiguous output.
  The LibTorch provider releases its native handle when the last Odin storage
  reference goes away.
- **Inputs.** Shape arrays are borrowed for the duration of the native call.
  Each `from_slice_*` copies the required prefix into LibTorch storage and
  can convert to another supported dtype. A scalar has rank zero and needs
  one element. A zero dimension requires no input data.
- **Odin outputs.** `shape` and `to_*_slice` allocate with `context.allocator`.
  Delete the returned slice with that same allocator. Typed copies require
  the matching dtype and return flat row-major values, including for
  strided views. The bridge checks the destination byte count before writing.
  `item_f64` and `item_i64` read a single element without returning a slice.
  For floating-point inputs, `item_i64` requires a finite value in
  `[-2^63, 2^63)` and truncates toward zero. The C function leaves the
  output untouched on failure.

## Error model

The bridge clears the thread-local error before each fallible operation.
Failure returns `NULL` for a tensor, `-1` for a signed integer query or
`false` for a boolean function. Read the borrowed `ot_last_error()` text
before the next operation on the same thread. It is `NULL` when clear.
`ot_tensor_free` preserves pending errors and accepts `NULL`. Diagnostic
strings from the C API remain library-owned.

Most Odin wrappers panic on errors. Recoverable tensor operations are
`try_zeros`, `try_from_slice_f64`, `try_reshape`, `try_slice`, `try_to_device`,
`try_matmul`, `try_backward_ex` and `try_to_f64_slice`. All dispatch through
the same Odin-owned core primitives and graph as their panicking counterparts.
Every Futhark slice kernel and tensor adapter also has a `try_*` form:
`try_vector_add`, `try_saxpy`, `try_row_sum_2d`, `try_matmul_2d`,
`try_vector_add_tensor`, `try_saxpy_tensor`, `try_row_sum_tensor` and
`try_matmul_tensor`. Check the error string before using a result. Success
returns `""`. Failure returns a copy allocated with `context.allocator` that
the caller must delete. If that allocator cannot store the error itself, the
wrapper panics. `library_version()` borrows a static string and requires no
cleanup.

## Tensor operations in the implemented CPU baseline

The [C header](bridge/include/odintorch.h), [Odin public wrappers](torch/torch.odin)
and [Odin semantic primitives](core/ops.odin) define the public tensor surface.
Dtype IDs are F32=0, F64=1, I64=2 and I32=3. All public operations validate
and dispatch through `core/ops.odin` to the active provider's `Provider_Ops`
entry in `core/provider.odin`.

- Create tensors with `zeros`, `ones`, `full`, `eye`, `arange` or
  `from_slice_f32/f64/i64/i32`. Shape arguments have at most 64 dimensions
  and creation dimensions must be nonnegative; Odin checks these rules before
  invoking a provider.
- Query rank, shape, element count, dtype, device, contiguity, gradient
  tracking and leaf status from Odin's tensor registry. Use `reshape` with at
  most one inferred dimension (`-1`), `transpose`, `slice`, `index_select`,
  `to_dtype` or `to_device`.
- Math includes tensor and floating-scalar add/subtract/multiply/divide,
  explicit integer-scalar `add_scalar_i64`/`sub_scalar_i64`/`mul_scalar_i64`,
  `matmul`, `pow_scalar`, `neg`, `abs`, `exp`, `log`, `sqrt`, `sin` and `cos`.
  Integer scalar operations preserve integer tensor dtype (I32 truncates the
  scalar and add/sub/mul wrap; I64 uses exact wrapping arithmetic) and preserve
  floating tensor dtype by converting the scalar to that floating dtype.
  Floating scalar operations on integer tensors still promote to F32.
  Reduce with `sum_all`, `mean_all`, `min_all`, `max_all`, `sum_dim`,
  `mean_dim` or `argmax`. The dimension reductions accept `keepdim`.
- Shape, broadcasting, axis, dtype and device validation is performed in Odin
  before provider execution. `validate_result_contract` first checks the
  metadata registered from the request, then independently asks the provider's
  `inspect_output` hook for `Actual_Output_Metadata` (actual backing shape,
  strides, offset, numel, dtype, device and byte extent) and compares it to
  Odin-owned expectations. Provider-reported metadata is verification input
  only and never populates registry metadata or public tensor semantics. The
  LibTorch verification-only ABI `ot_tensor_inspect_metadata` reports actual
  `torch::Tensor` metadata for that check; the native inspector also verifies
  native storage byte counts and view bounds. LibTorch primitives never supply
  metadata, layout, broadcasting or autograd policy back to Odin.
- Native_CPU integer arithmetic uses dtype-specific integer execution rather
  than conversion through f64. Binary add/sub/mul, neg, abs, matmul, sum_all,
  sum_dim, min/max/argmax comparisons and index_select preserve exact i64 and
  i32 values, including exact I64 behavior above 2^53 and two's-complement
  wrapping overflow; i32 reductions promote to i64 and i32 matmul remains i32,
  matching PyTorch 2.7.1 CPU semantics.

## Autograd

Odin owns differentiation semantics for every provider, including LibTorch.
Public forward operations create provider tensors and attach `Grad_Node`
records in `core/autograd.odin`; LibTorch handles are created without
autograd tracking. Backward traverses Odin's topological graph, computes
gradient tensors with Odin's provider primitives, accumulates gradients, and
manages gradient lifetime in Odin.

Set `requires_grad` on floating-point leaves at creation or with
`set_requires_grad`. Disabling gradients on a non-leaf fails. Use `detach`
to obtain a separate handle outside the graph. Pair `guard := torch.begin_no_grad()`
with `defer torch.end_no_grad(guard)` on the same thread to restore the
previous gradient mode. This controls graph recording for operations inside
the scope.

Use `backward` for a one-element loss and `backward_with_grad` for a
vector-Jacobian product. Explicit gradients must have exactly the output shape
and must use the same provider and device as the output; Odin rejects
mismatches before accumulating gradients or consuming the graph, so the caller
can retry. `backward_ex` accepts an optional gradient and explicit
`retain_graph` and `create_graph` flags, both false by default. Retain the
graph if a later pass needs the same saved intermediates.

Leaves accumulate gradients. Call `retain_grad` on a non-leaf before backward
to retain its gradient too. For an unavailable gradient, `torch.grad` returns
`(Tensor{}, false)` with no error. A successful `grad` returns an owning
reference sharing the gradient buffer. `zero_grad` zeroes an existing buffer
in place through the provider's `mutate_zero` primitive (a native copy on
`Native_CPU` or `ot_tensor_zero_data` on `LibTorch`) and does nothing if
absent. Clone a gradient before zeroing if a snapshot is needed.

`clear_grad` removes the tensor's reference to its gradient. It is safe to
repeat, and any previously acquired gradient handle remains valid. The next
backward pass starts fresh. With `create_graph = true`, Odin records
derivative computations as new graph nodes so higher-order derivatives work
without LibTorch autograd. Clear each such gradient after acquiring the
derivative handles you need; zeroing alone leaves the reference in place.

The `higher_order` contract differentiates x³ at x = 3. It retains the graph
and creates a derivative graph on the first pass, obtains the first
derivative (27), clears the leaf gradient and differentiates the saved
handle to obtain 18. Both are computed through Odin's graph on either CPU
provider.

## Device policy (CPU-only baseline)

Device semantics are owned by Odin (`core.core.check_device` and the public
provider queries). CPU index 0 is available; CUDA and ROCm requests are
rejected before any provider execution with a clear Odin error and no CPU
fallback. `make_device` in the LibTorch bridge also rejects GPU kinds as
defense in depth:

- `OT_DEVICE_CPU` requires index 0 and returns `torch::kCPU`.
- `OT_DEVICE_CUDA` throws a clear error: this build enables only CPU.
- `OT_DEVICE_ROCM` throws a clear error: ROCm execution is not enabled or
  verified in this build.
- Unknown device ids are invalid arguments.

`torch.device_available(CPU)` is true; CUDA and ROCm report false; CPU device
count is 1. A failed device request never returns a CPU tensor by fallback.
`to_device` currently only accepts CPU. There is no HIP stream, memory-pool,
or device-guard integration.

Enabling GPU paths requires suitable hardware, a matching LibTorch build
and verification recorded in `DEVELOPMENT_LOG.md`.

## Kernel dispatch contract

`Kernel_Provider_Ops` exposes `provider_id`, `capabilities` and a computational
`execute` entry point. `Kernel_Request` carries a `Kernel_Op` (`Vector_Add`,
`Saxpy`, `Row_Sum`, `Matmul`), raw input byte slices and dimensions, `alpha`,
output shape, dtype and device. A kernel provider returns a `Kernel_Result`
with independently reported actual metadata and owned `data` bytes; it never
creates registry tensors or storage. `kernel_dispatch` validates the provider
id, kernel capability, request counts and dimensions, calls `execute`, then
validates result metadata and byte count against the request before handing
bytes to Odin. `register_kernel_provider` requires a non-null `execute`.

Generic Odin operations `core.op_kernel_vector_add`, `op_kernel_saxpy`,
`op_kernel_row_sum` and `op_kernel_matmul` traverse this contract, create the
output tensor through the storage provider of the input tensors, and attach
Odin-owned gradient nodes, so differentiation stays in Odin. The independent
minimal provider in `providers/minimal_kernel` registers `minimal_vector_add`
with only F32 `Vector_Add`, no storage callbacks and no tensor framework.
Futhark registers `execute = futhark_execute_kernel`; its slice wrappers and
tensor adapters dispatch through `core.kernel_dispatch` and the generic
`op_kernel_*` operations.

## Futhark integration

`scripts/build.sh` generates a C library from `kernels/vector_ops.fut` using
`FUTHARK_BACKEND=c` (default) or `multicore`. Both produce
`build/lib/libodintorch_kernels.so`. The multicore build also links pthreads.

| Generated entry | Odin slice wrapper | Tensor adapter | F32 result |
| --- | --- | --- | --- |
| `vector_add` | `vector_add` | `vector_add_tensor` | Pairwise sum of two vectors |
| `saxpy` | `saxpy` | `saxpy_tensor` | `alpha * x + y` |
| `row_sum` | `row_sum_2d` | `row_sum_tensor` | One sum per matrix row |
| `matmul_f32` | `matmul_2d` | `matmul_tensor` | Product of m×k and k×n matrices |

The slice wrappers use flat row-major storage. They check matrix sizes
before multiplication and return zero-initialized results when a dimension
is zero. For example, m×0 times 0×n produces m×n zeros. Empty vector calls
skip the kernel. Delete returned slices with the allocating Odin allocator.

Every supported Futhark execution path has defined failure behavior through
independent worker containment: `vector_add`, `saxpy`, `row_sum_2d`,
`matmul_2d`, and all four tensor adapters spawn the standalone
`build/bin/odintorch_futhark_worker` executable via `posix_spawn` (never
`fork` in the parent), create a worker-local Futhark context, exchange a
versioned binary-framed protocol over bounded non-blocking pipes, and enforce
an `OT_FUTHARK_TIMEOUT_MS` monotonic deadline (default 10000 ms, bounded
1..600000 ms). Every `waitpid` result is checked (including EINTR/NOHANG
handling); on timeout or protocol failure the worker receives SIGKILL and is
reaped deterministically, and all pipe descriptors are closed. Futhark
ignores SIGPIPE before worker execution and marks all four worker pipe
endpoints close-on-exec immediately after creation, so a worker dying during
request transmission yields a contained EPIPE error without killing the
parent and concurrent workers inherit no peer pipe descriptors. OOM aborts,
crashes, signals, short writes or timeouts become an owned error beginning
`Futhark: isolated worker ...`. Each kernel and adapter has a recoverable
`try_*` form returning that error; normal wrappers panic with the contained
error instead of terminating the parent process. `try_vector_add_isolated`
remains as a compatibility alias for the original isolated vector-add entry
point. Futhark registers through `core.register_kernel_provider` as the
kernel-only `"futhark"` provider (`Kernel_Capabilities`); it provides no
storage capabilities and is not a tensor storage backend. Future BLAS, LAPACK,
ROCm and CUDA integrations can use the same kernel-provider contract without
implementing artificial tensor storage.

Tensor adapters validate dtype, rank, shape, provider and device in Odin, then
call `core.op_kernel_vector_add`/`op_kernel_saxpy`/`op_kernel_row_sum`/
`op_kernel_matmul`. Those generic operations dispatch through
`core.kernel_dispatch` to Futhark's raw-byte kernel executor, validate the
returned metadata, create output storage through the input tensor provider,
and attach Odin-owned gradient nodes (`op_kernel_vector_add`,
`op_kernel_saxpy`, `op_kernel_row_sum`, `op_kernel_matmul`). Tracked
`Native_CPU` and `LibTorch` tensors therefore differentiate through the same
Odin graph; no provider autograd connection crosses the boundary. Legacy
`op_futhark_*_result` helpers remain compatible wrappers.

Pair `create_context()` with `destroy_context(&ctx)`. Futhark 0.30.1 keeps
its config in use until context destruction, so the wrapper frees the
context first and the config second. Generated arrays are released with
their rank-specific free functions. Worker-local contexts follow the same
rule, and kernel failures copy diagnostics and release the Futhark error
string with `libc.free` inside the worker.

## Validation architecture

- **C ABI smoke test** (`bridge/tests/smoke.c`): compiles as C (not C++),
  exercises creation, metadata, copy, autograd, error path (undersized buffer
  sets last error) and ROCm rejection.
- **Odin tests** (`tests/odin/main.odin`): semantic checks for creation,
  shapes, views, copies, dtypes, autograd leaf rules and Futhark values; emits
  machine-readable `RESULT` lines for numerical comparisons.
- **PyTorch reference check** (`tests/python/emit_oracle.py` and
  `tests/run.pl`): Python serializes the same 38 cases from PyTorch 2.7.1+cpu;
  Perl compares dtype, shape, count and values with F32 tolerance `1e-5`,
  F64 tolerance `1e-10`, and exact integers.
- **Independent observation inventories** (`tests/verification/Observations.pm`
  and `tests/run.pl`): Perl hard-codes the 38 oracle and 30 native observation
  names and rejects malformed, duplicate, missing or unexpected results rather
  than allowing coverage to shrink silently. `parse_result_lines` and
  `parse_obs_lines` lexically validate every numeric token before conversion
  (strict integer tokens with i32/i64 range checks for integer RESULT dtypes,
  strict decimal/exponent/nan/inf tokens for floating dtypes), preserve
  integer RESULT values as canonical decimal strings, and reject malformed
  tokens with no numeric-coercion warnings. `Observations::compare_observations`
  owns the comparator and compares integer observations as exact canonical
  decimal strings rather than floating-point numbers.
- **Convergence regression suite** (`tests/convergence/run.pl`): seven
  Perl-controlled subtests cover Odin-owned LibTorch differentiation (with an
  `LD_PRELOAD` shim forbidding public LibTorch autograd/metadata ABI symbols),
  native provider parity, Odin-owned semantic validation, containment across
  all Futhark paths under OOM injection, inventory integrity, provider
  capabilities and documentation accuracy.
- **Adversarial regression suite** (`tests/adversarial/run.pl`): nine
  Perl-controlled subtests establish the OT-001..OT-005 corrections and the
  later hardening independently: native integer boundary/overflow probes on
  both providers, chunked registry pointer-stability plus live-resource
  shutdown cleanup and stale-handle rejection across reinitialization,
  faulty-provider actual-output mismatch rejection plus layout operations,
  worker timeout/cleanup/multithreaded containment probes and a source
  assertion that Futhark uses no in-process fork, malformed observation tokens
  and exact integer comparison, storage/kernel capability registration,
  kernel dispatch with the minimal independent provider and generic Odin
  differentiation, explicit integer scalar precision/parity on Native_CPU and
  LibTorch, and worker SIGPIPE survival plus concurrent descriptor isolation.
  `tests/run.pl` invokes this suite as its final subtest.

The comparison is reproducible because inputs and operation order are
hard-coded identically in both test files. It is not a fuzz or property test
suite and does not cover every ABI error path.
