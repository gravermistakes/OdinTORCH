# OdinTORCH Architecture

This document describes the verified CPU baseline. Anything marked unverified
is not a supported path.

## Layering

```
Odin user code
   |
   +-- odintorch:torch   (Tensor handles, math, autograd, explicit destroy)
   |       |
   |       +-- foreign ABI: bridge/include/odintorch.h
   |               |
   |               +-- libodintorch.so (bridge/src/odintorch.cpp)
   |                       |
   |                       +-- torch::Tensor / ATen functions / LibTorch autograd
   |
   +-- odintorch:futhark (Context, Futhark array bindings, tensor adapters)
           |
           +-- libodintorch_kernels.so (generated from kernels/vector_ops.fut)
           +-- odintorch:torch (copies tensors to/from slices)
```

The Odin packages never include C++ headers and never call mangled C++
symbols. The only native contract exposed to Odin is `bridge/include/odintorch.h`
(ABI version 1). The bridge is compiled and linked against one LibTorch build
and uses LibTorch's C++ API internally.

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

`ot_tensor` owns one `torch::Tensor` by value (an intrusive reference-counted
handle to ATen storage and autograd metadata). Odin's `Tensor` owns one
`ot_tensor*`:

- Creation and operations return a new handle. Inputs are never consumed.
- Operations that return views in ATen (for example `reshape`, `transpose`)
  still get a new wrapper handle; ATen may share storage internally. That is an
  internal detail, not a zero-copy interoperability claim.
- `clone` makes an independent tensor; `detach` creates a non-autograd view
  that shares storage; `contiguous` returns a contiguous tensor.
- The caller must call `torch.destroy(&t)`. The Odin wrapper calls
  `ot_tensor_free` and sets the handle to `nil`, so repeated destruction is a
  safe no-op. There is no hidden finalizer or garbage collection.
- `from_slice_f32/f64/i64` clones the caller's buffer into LibTorch-owned
  storage. It never keeps the caller's pointer.
- `to_f32_slice`/`to_f64_slice`/`to_i64_slice`/`to_i32_slice` allocate a new
  Odin slice, copy through a contiguous CPU buffer in the bridge, and return
  it. Free it with `delete`.
- `ot_tensor_item_f64/i64` returns one scalar from a one-element tensor.

## Error model

C ABI rules (`bridge/include/odintorch.h`):

- Every fallible native call clears the thread-local error at entry.
- On error, tensor-returning functions return `NULL`; predicates return
  `false`; numeric queries return `-1`; copying/scalar functions return
  `false`.
- The error text is available from `ot_last_error()` until the next call on the
  same thread. It is `NULL` when no error is pending.
- `ot_tensor_grad` returns `NULL` with an empty last error when a leaf has no
  gradient. That is not an error. Odin's `torch.grad` handles this by checking
  `ot_last_error()` after a `NULL` handle and returning `(Tensor{}, false)`.
- `ot_tensor_free(NULL)` is a no-op.

Current Odin policy: wrappers call an internal `fail()`, which panics with the
native error message. This keeps the first API small and avoids silent ignored
errors. A future recoverable API can add explicit result returns without
changing the C ABI.

## Tensor operations in the baseline

Supported dtype ids: `F32=0`, `F64=1`, `I64=2`, `I32=3`.
Supported device kinds: `CPU=0`, `CUDA=1`, `ROCM=2`.

Creation: `zeros`, `ones`, `full`, `eye`, `arange`, `from_slice_f32`,
`from_slice_f64`, `from_slice_i64`.

Metadata: rank, numel, per-dimension sizes, dtype, device kind/index,
requires-grad, leaf, contiguity.

Layout/conversion: clone, detach, reshape (one `-1` allowed), transpose,
contiguous, dtype conversion, device conversion.

Mathematics: add, sub, mul, div, matmul; add/sub/mul/div by scalar; pow by
scalar; neg, abs, exp, log, sqrt, sin, cos; sum all, sum along one dimension
(with optional keepdim), mean all.

Autograd: set requires-grad on a leaf, scalar `backward`, `backward_with_grad`
vector-Jacobian product, `zero_grad`, `has_grad`, `grad`. Gradients are
accumulated by LibTorch into leaf `.grad()` tensors. Non-leaf gradients are not
exposed; `has_grad` and `grad` report no gradient for non-leaves. `zero_grad`
zeroes an existing gradient buffer in place and does not free it. There is no
retain-graph, create-graph, or higher-order API yet.

Bounds and errors: rank > 64 is rejected by the bridge; negative creation
dimensions are rejected; reshape accepts only `-1` as an inferred dimension;
dimension indices are normalized and range-checked in the bridge; scalar-only
operations reject non-scalar tensors; output-buffer copies check byte size.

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

ROCm/HIP remains an architectural placeholder. PyTorch's device type enum
contains `HIP`, and ROCm builds use a HIP runtime behind the CUDA-facing API
surface, but neither `at::kHIP` nor a HIP LibTorch build was available or
tested here. Enabling GPU paths requires a ROCm machine, a matching LibTorch
ROCm build, and real tests recorded in `DEVELOPMENT_LOG.md`.

## Futhark integration

`kernels/vector_ops.fut` defines two 1-D F32 entry points:

- `vector_add(n, xs, ys) = map2 (+) xs ys`
- `saxpy(alpha, n, xs, ys) = map2 (\x y -> alpha * x + y) xs ys`

`scripts/build.sh` runs:

```
futhark c --library -o build/generated/odintorch_kernels kernels/vector_ops.fut
cc -O2 -fPIC -shared build/generated/odintorch_kernels.c \
  -o build/lib/libodintorch_kernels.so -lm
```

`futhark/futhark.odin` declares the generated `futhark_context_*`,
`futhark_new_f32_1d`, `futhark_free_f32_1d`, `futhark_values_f32_1d`, and
`futhark_entry_*` C functions with opaque handles. It provides:

- `create_context` / `destroy_context`
- `vector_add(ctx, a, b) -> []f32`
- `saxpy(ctx, alpha, x, y) -> []f32`
- `vector_add_tensor(ctx, a, b) -> torch.Tensor`
- `saxpy_tensor(ctx, alpha, x, y) -> torch.Tensor`

Data flow is explicit and copied both ways:

```
torch.Tensor (rank 1, F32)
  -> to_f32_slice (LibTorch -> Odin buffer)
  -> futhark_new_f32_1d (Odin buffer -> Futhark internal array)
  -> generated entry point
  -> futhark_context_sync
  -> futhark_values_f32_1d (Futhark array -> Odin output buffer)
  -> from_slice_f32 (Odin buffer -> new torch.Tensor)
```

Each generated entry point returns an `int` status (0 is success); a non-zero
status or a `NULL` output triggers error reporting using
`futhark_context_get_error`. The returned error string is allocated by the
generated library and released with `libc.free`.

Context lifetime detail (verified after a failed run): Futhark 0.30.1's
`futhark_context_new` stores the config pointer and sets `cfg->in_use = 1`;
`futhark_context_config_free` asserts `!cfg->in_use`. Therefore `Context`
stores both the context and config handles and frees the context first, then
the config. Freeing the config immediately after context creation aborts the
process.

Empty inputs return an empty slice before creating Futhark arrays. This path,
GPU Futhark backends, large workloads, and Futhark multidim arrays are not
validated by the current tests. Futhark kernels are not differentiated by
LibTorch autograd.

## Validation architecture

- **C ABI smoke test** (`bridge/tests/smoke.c`): compiles as C (not C++),
  exercises creation, metadata, copy, autograd, error path (undersized buffer
  sets last error) and ROCm rejection.
- **Odin tests** (`tests/odin/main.odin`): semantic checks for creation,
  shapes, views, copies, dtypes, autograd leaf rules and Futhark values; emits
  machine-readable `RESULT` lines for numerical comparisons.
- **PyTorch reference check** (`tests/python/check_reference.py`): recomputes
  the same 21 cases in PyTorch 2.7.1+cpu and checks dtype, shape, count and
  values. F32 tolerance is `1e-5`; F64 tolerance is `1e-10`; integers must
  match exactly. `scripts/test.sh` requires the `ODIN_TESTS_PASSED` marker and
  compares all reference cases.

The comparison is reproducible because inputs and operation order are
hard-coded identically in both test files. It is not a fuzz or property test
suite and does not cover every ABI error path.
