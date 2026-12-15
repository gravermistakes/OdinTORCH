# AGENTS.md — working context for OdinTORCH

Read this file first. It is a persistent handoff across independent coding
sessions. Keep it, `ARCHITECTURE.md`, `ROADMAP.md`, `DECISIONS.md` and
`DEVELOPMENT_LOG.md` aligned whenever code or verified facts change.

## Mission and design rules

OdinTORCH is an open-source, Odin-native scientific computing interface:

- LibTorch and ATen for tensor mathematics.
- LibTorch autograd for automatic differentiation.
- Futhark for compiled, data-parallel mathematical kernels.
- ROCm/HIP for AMD GPU acceleration (planned; not yet established).
- CPU execution for portability and reference validation.

Rules:

1. It is a general-purpose scientific computing library first. Do not add
   layer, token, transformer, activation or forward-pass abstractions unless
   the user explicitly asks for them.
2. Preserve Odin's data-oriented style, explicit memory management and C
   interoperability.
3. Never claim zero-copy interoperability, complete API coverage, or GPU
   compatibility without a recorded test. State what is unverified.
4. CORV-US is a separate downstream research project. Do not impose its
   cognitive architecture on OdinTORCH.
5. Prefer small, verified increments over broad untested bindings.

## Verified state (2026-12-15)

Tested environment: Ubuntu 24.04 x86_64, 2 vCPU, no GPU. Toolchain:
LibTorch 2.7.1+cpu (cxx11 ABI), PyTorch 2.7.1+cpu, Odin dev-2026-12
(`nightly:709b1cf`), Futhark 0.30.1, GCC 13.3.0, Clang 18.1.3 for Odin
linking, CMake 4.5.1.

Working and tested:

- `bridge/`: `libodintorch.so` with opaque handles and a C ABI over LibTorch.
  Pure C consumer smoke test passes.
- `torch/` (Odin package `torch`): creation (`zeros`, `ones`, `full`, `eye`,
  `arange`, `from_slice_f32/f64/i64`), metadata, typed copies, clone/detach,
  reshape/transpose/contiguous, dtype/device conversion, elementwise math,
  matmul, reductions, unary math, autograd, explicit `destroy`.
- Autograd: leaf `requires_grad`, scalar `backward`, vector-Jacobian
  `backward_with_grad`, leaf `grad`, gradient accumulation, `zero_grad`.
- `futhark/` + `kernels/vector_ops.fut`: Futhark C-backend library generated
  at build time; 1-D F32 `vector_add` and `saxpy`; explicit-copy tensor
  adapters.
- Tests: 21 numerical cases compared with PyTorch 2.7.1+cpu. All passed;
  observed max float absolute error was 0.0. Semantic tests cover shapes,
  errors in the C smoke test, leaf grad behavior and Futhark values.

Not established / unverified:

- ROCm/HIP and CUDA execution. GPU device requests return a clear error in this
  CPU-only bridge. `Device_Kind.ROCM` exists for API stability, not as a
  working backend.
- GPU memory sharing, streams and synchronization.
- Zero-copy exchange of any kind. Tensor/slice and Futhark paths copy.
- Full ATen coverage; only the operations listed in `odintorch.h` exist.
- Non-leaf `.grad()` (not exposed), higher-order gradients, forward-mode AD,
  `retain_graph`, optimizers, indexing/slicing, broadcasting-specific helpers.
- Futhark 2-D/multi-dimensional arrays or GPU backends (only 1-D F32 kernels on
  the C backend are integrated).

## Repository map

```
CMakeLists.txt              C++ bridge + C smoke target
bridge/include/odintorch.h  C ABI (ABI version 1); source of truth for native API
bridge/src/odintorch.cpp    C++ bridge; every entry catches C++ exceptions
bridge/tests/smoke.c        Pure C smoke test and error-path test
torch/c.odin                Raw foreign declarations for the C ABI
torch/torch.odin            Odin package API (opaque Tensor, explicit destroy)
futhark/futhark.odin        Raw Futhark bindings + 1-D tensor adapters
kernels/vector_ops.fut      Futhark source (vector_add, saxpy)
tests/odin/main.odin        Semantic, autograd, Futhark and RESULT emission
tests/python/check_reference.py  Independent PyTorch reference comparison
scripts/build.sh            CMake + Futhark generation + Odin test build
scripts/test.sh             build + C smoke + Odin tests + PyTorch checker
```

Build artifacts live under `build/` and are gitignored. Generated Futhark C
and headers are not committed; `scripts/build.sh` regenerates them.

## Build and checks

Required environment for scripts:

```bash
export LIBTORCH_ROOT=/path/to/libtorch
export ODIN=/path/to/odin
export FUTHARK=/path/to/futhark
export CMAKE=/path/to/cmake
export CC=cc
export PYTHON=/path/to/python-with-torch   # for scripts/test.sh
./scripts/test.sh
```

- `odin` must be able to find `clang` on `PATH` on Linux.
- `scripts/build.sh` copies `build/cmake/libodintorch.so` to
  `build/lib/libodintorch.so`, generates
  `build/lib/libodintorch_kernels.so`, and builds
  `build/bin/odintorch_odin_tests` with `-collection:odintorch=<repo root>`.
- Link flags in `scripts/build.sh` set RPATHs for `build/lib` and
  `$LIBTORCH_ROOT/lib`.

Checks to run after changes:

- C ABI change: run `scripts/test.sh` (it rebuilds and runs the C smoke test).
- Numerical op change: add or update a case in both `tests/odin/main.odin` and
  `tests/python/check_reference.py`; keep shapes, dtype and values in sync.
- UI/browser checks do not apply; this is a native library and CLI test suite.

## How to add a native operation

1. Add the C declaration to `bridge/include/odintorch.h` with a comment for
   ownership/error convention. Keep ABI version 1 unless the contract breaks.
2. Implement it in `bridge/src/odintorch.cpp` inside `OT_BEGIN` / `OT_END(...)`
   (or `OT_END_VOID()`), validate handles and arguments, and convert exceptions
   to the thread-local last error. Never let a C++ exception cross `extern "C"`.
3. Add the matching declaration to `torch/c.odin` (exact C types: `i32`, `i64`,
   `c.size_t`, `f64`, `bool`, `[^]T`, `rawptr`).
4. Add the Odin wrapper to `torch/torch.odin`. Return a new `Tensor` through
   `wrap`; use `fail()` on NULL/false/native error. Do not consume inputs.
5. Add a test. If the operation has numerical output that should match
   PyTorch, emit it with `emit_result` and add the same expression to
   `tests/python/check_reference.py`.
6. Run `scripts/test.sh` and record the result in `DEVELOPMENT_LOG.md`.

Keep functions narrow. Do not add an abstraction merely because a neural
network usually has it.

## Conventions and pitfalls

- **ABI**: LibTorch exports C++ symbols, not a stable general C tensor ABI.
  The existing AOTInductor `aoti_torch_*` shim is a stable C ABI for certain
  ATen ops aimed at compiled models, not a general autograd API. See ADR-001.
  Do not bind directly to mangled `_ZN2at` symbols from Odin.
- **Opaque handle**: in Odin, `Tensor` is `{ handle: ^OT_Tensor }`. The zero
  value is invalid. `destroy` sets `handle = nil`; double destroy is safe.
- **Error convention**: C returns NULL/false/-1 on error and sets a
  thread-local message. Native functions clear the error on entry.
  `ot_tensor_grad` returns NULL with an empty error when no gradient exists;
  check `ot_last_error()` or `has_grad` if the distinction matters.
- **Odin error policy**: current wrappers `panic` with the native message.
  This is intentional for the baseline. If adding a recoverable API, keep the
  existing wrappers as thin adapters and test both paths.
- **Copy semantics**: `from_slice_*` clones caller data; `to_*_slice` copies
  through `.cpu().contiguous()`; Futhark adapters copy both ways. There is no
  zero-copy path. Do not describe internal shared storage of views as
  zero-copy interoperability.
- **Autograd**: use `t.value.backward()` on the C++ tensor; leaf `.grad()` only.
  Non-leaf `.grad()` is suppressed to avoid LibTorch's warning. `zero_grad`
  zeroes an existing gradient buffer and is a no-op before a gradient exists.
- **Futhark 0.30.1 lifetime**: the generated `futhark_context_new` marks the
  config `in_use`; freeing the config before `futhark_context_free` aborts with
  `Assertion '!cfg->in_use' failed`. `futhark.Context` therefore owns both
  handles and frees context first, then config.
- **Futhark C signatures**: `futhark_entry_*` return `int` status (0 success),
  take an opaque context and arrays, and produce `out` unless allocation fails.
  Always call `futhark_context_sync` before reading outputs, even though the C
  backend is synchronous today.
- **Odin keywords**: `cast` is a keyword; do not use it as a variable name.
  The stdlib `libc.free` is used to release Futhark's allocated error string.
- **C++ flags**: `find_package(Torch)` supplies include dirs, libraries and
  `_GLIBCXX_USE_CXX11_ABI=1`; keep `TORCH_CXX_FLAGS` in the target compile
  options. Changing LibTorch major/minor/ABI requires a rebuild and reverify.
- **No GPU fallback**: never silently create a CPU tensor for a GPU request.
  Current `make_device` throws for CUDA and ROCm, which the ABI reports as an
  error.
- **Tests**: `RESULT` lines include `name dtype rank dims... count values...`.
  The Python checker verifies dtype, shape, value count and values. Keep the
  Odin and Python hard-coded inputs and operation order in sync.
- **Keep the log honest**: failed experiments belong in `DEVELOPMENT_LOG.md`
  (for example the Futhark config lifetime abort). Do not edit history to make
  a path look tested when it was not.

## Immediate next work

See `ROADMAP.md`. The highest-priority unverified item is a real ROCm/HIP
machine with a matching ROCm LibTorch build. Until then, do not implement
speculative GPU sharing or claim HIP support. Broadening the CPU operator set
and adding tests is safe; GPU code must stay clearly marked and unverified.
