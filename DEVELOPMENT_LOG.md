# OdinTORCH Development Log

Newest entries at the top. Record environment, decisions, failures and
reproducible test results. Do not rewrite history to make unverified behavior
look tested.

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
