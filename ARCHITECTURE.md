# OdinTORCH Architecture

This document describes the implemented Odin-owned CPU architecture. Anything
marked unverified (such as GPU execution) is not a supported path.

## Layering

```
Odin user code
   |
   +-- odintorch:core    (Tensor_Id/Storage_Id, generation-checked ownership,
   |                      semantic validation, Native_CPU provider,
   |                      Odin-owned reverse-mode differentiation)
   |
   +-- odintorch:torch   (Public API, Provider switching: LibTorch / Native_CPU)
   |       |
   |       +-- foreign ABI: bridge/include/odintorch.h -> libodintorch.so
   |
   +-- odintorch:futhark (Context, Futhark c/multicore kernels, subprocess
                          containment, Odin-tracked Native_CPU adapters)
```

Odin owns public tensor identity, shape/rank/stride/dtype/device validation,
generation-checked lifetime management, provider selection, and the Odin-owned
differentiation graph (`core/core.odin`, `core/native_provider.odin`,
`core/autograd.odin`). LibTorch and Futhark are acceleration providers behind
explicit boundaries. Verification orchestration and mathematical assertions live
in Perl (`tests/run.pl`), with Python (`tests/python/emit_oracle.py`) restricted
to PyTorch behavioral oracle serialization.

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

A heap-allocated `ot_tensor` holds one reference-counted `torch::Tensor`.
Each tensor result, including a gradient, gets its own wrapper. Operations
borrow input handles. The following lifetimes are distinct.

- **Wrapper.** Call `torch.destroy(&t)` for each owned result. This deletes
  the C++ wrapper and clears that variable. Assignment copies the pointer
  without acquiring a reference. Never use or destroy an alias after release.
- **Storage.** Views such as transpose and slice can share storage.
  `reshape` and `contiguous` may reuse storage. `detach` shares storage but
  disconnects the result from the graph. `clone` copies the data. LibTorch
  releases storage when the last reference goes away.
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

Most Odin wrappers panic on errors. Recoverable operations are
`try_zeros`, `try_from_slice_f64`, `try_reshape`, `try_slice`, `try_to_device`,
`try_matmul`, `try_backward_ex` and `try_to_f64_slice`. Check the error string
before using a result. Success returns `""`. Failure returns a copy allocated
with `context.allocator` that the caller must delete. If that allocator cannot
store the error itself, the wrapper panics. `library_version()` borrows a
static string and requires no cleanup.

## Tensor operations in the baseline

The [C header](bridge/include/odintorch.h) and [Odin wrappers](torch/torch.odin)
define the full public tensor surface. Dtype IDs are F32=0, F64=1, I64=2
and I32=3.

- Create tensors with `zeros`, `ones`, `full`, `eye`, `arange` or
  `from_slice_f32/f64/i64/i32`. The bridge accepts shape arguments of at
  most 64 dimensions. Creation dimensions must be nonnegative.
- Query rank, shape, element count, dtype, device, contiguity, gradient
  tracking and leaf status. Use `reshape` with at most one inferred dimension
  (`-1`), `transpose`, `slice`, `index_select`, `to_dtype` or `to_device`.
- Math includes tensor and scalar add/subtract/multiply/divide, `matmul`,
  `pow_scalar`, `neg`, `abs`, `exp`, `log`, `sqrt`, `sin` and `cos`.
  Reduce with `sum_all`, `mean_all`, `min_all`, `max_all`, `sum_dim`,
  `mean_dim` or `argmax`. The dimension reductions accept `keepdim`.

## Autograd

Set `requires_grad` on floating-point leaves at creation or with
`set_requires_grad`. Disabling gradients on a non-leaf fails. Use `detach`
to obtain a separate handle outside the graph. Pair `guard := torch.begin_no_grad()` with
`defer torch.end_no_grad(guard)` on the same thread to restore the previous
gradient mode. This controls graph recording for operations inside the scope.

Use `backward` for a one-element loss and `backward_with_grad` for a
vector-Jacobian product. Explicit gradients must have exactly the output
shape. The bridge rejects mismatches before accumulating gradients or
consuming the graph, so the caller can retry. `backward_ex` accepts an
optional gradient and explicit `retain_graph` and `create_graph` flags, both false by default.
Retain the graph if a later pass needs the same saved intermediates.

Leaves accumulate gradients. Call `retain_grad` on a non-leaf before backward
to retain its gradient too. For an unavailable gradient, `ot_tensor_grad`
returns `NULL` with no error and `torch.grad` returns `(Tensor{}, false)`.
A successful `grad` returns a handle sharing the gradient buffer. `zero_grad`
clears an existing buffer in place and does nothing if absent. Clone a
gradient before zeroing if a snapshot is needed.

`clear_grad` removes the tensor's reference to its gradient. It is safe to
repeat, and any previously acquired gradient handle remains valid. The next
backward pass starts fresh. With `create_graph = true`, LibTorch can form a
cycle between a leaf and its gradient. Clear each such gradient after
acquiring the derivative handles you need. Zeroing alone leaves the
reference in place.

The `higher_order` contract differentiates x³ at x = 3. It retains the graph
and creates a derivative graph on the first pass, obtains the first
derivative (27), clears the leaf gradient and differentiates the saved
handle to obtain 18. This verifies one scalar second derivative.

## Device policy (CPU-only baseline)

`make_device` in the bridge:

- `OT_DEVICE_CPU` requires index 0 and returns `torch::kCPU`.
- `OT_DEVICE_CUDA` throws a clear error: this build enables only CPU.
- `OT_DEVICE_ROCM` throws a clear error: ROCm execution is not enabled or
  verified in this build.
- Unknown device ids are invalid arguments.

`ot_device_available(CPU)` is true; CUDA and ROCm report false; CPU device
count is 1. A failed device request never returns a CPU tensor by fallback.
`to_device` currently only accepts CPU. There is no HIP stream, memory-pool,
or device-guard integration.

Enabling GPU paths requires suitable hardware, a matching LibTorch build
and verification recorded in `DEVELOPMENT_LOG.md`.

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

Tensor adapters copy F32 data into Odin slices, then into Futhark arrays.
They synchronize before reading results, copy back through Odin slices into
new tensors, and release intermediate buffers. No autograd connection
crosses this boundary.

Pair `create_context()` with `destroy_context(&ctx)`. Futhark 0.30.1 keeps
its config in use until context destruction, so the wrapper frees the
context first and the config second. Generated arrays are released with
their rank-specific free functions. Kernel failures panic after copying
the diagnostic and releasing the Futhark error string with `libc.free`.

## Validation architecture

- **C ABI smoke test** (`bridge/tests/smoke.c`): compiles as C (not C++),
  exercises creation, metadata, copy, autograd, error path (undersized buffer
  sets last error) and ROCm rejection.
- **Odin tests** (`tests/odin/main.odin`): semantic checks for creation,
  shapes, views, copies, dtypes, autograd leaf rules and Futhark values; emits
  machine-readable `RESULT` lines for numerical comparisons.
- **PyTorch reference check** (`tests/python/check_reference.py`): recomputes
  the same 38 cases in PyTorch 2.7.1+cpu and checks dtype, shape, count and
  values. F32 tolerance is `1e-5`; F64 tolerance is `1e-10`; integers must
  match exactly. `scripts/test.sh` requires the `ODIN_TESTS_PASSED` marker and
  compares all reference cases.

The comparison is reproducible because inputs and operation order are
hard-coded identically in both test files. It is not a fuzz or property test
suite and does not cover every ABI error path.
