# OdinTORCH

Odin-native scientific computing over LibTorch, ATen, LibTorch autograd and
Futhark-generated kernels. OdinTORCH is a general-purpose tensor library first,
not a layer-based neural-network framework. It keeps Odin's explicit memory
ownership and C interoperability.

For the joy of computation.

## Status (2026-12-15)

This repository contains a **CPU-only baseline**. It is real, tested, and
deliberately small.

| Area | State |
| --- | --- |
| LibTorch C ABI investigation | Measured on LibTorch 2.7.1+cpu; see `ARCHITECTURE.md` |
| C++ bridge and C ABI | Working; pure C smoke test passes |
| Tensor creation, metadata, copies, destruction | Working for F32, F64, I64, I32 |
| Tensor manipulation and mathematics | Reshape, transpose, contiguous, dtype/device conversion, elementwise ops, matmul, sums, mean, unary math |
| LibTorch autograd | Working for scalar `backward`, vector-Jacobian `backward_with_grad`, leaf grads, accumulation, `zero_grad` |
| CPU execution | Working and tested |
| ROCm/HIP execution | **Not established and not tested.** No AMD GPU or ROCm build was available. GPU device requests fail with a clear error. |
| CUDA execution | **Not established and not tested.** |
| Futhark integration | Futhark 0.30.1 C backend, two 1-D F32 kernels, explicit-copy tensor adapters, tested |
| GPU memory sharing and synchronization | **Not started.** No zero-copy interoperability is claimed. |
| Numerical validation | 21 cases compared with PyTorch 2.7.1+cpu; all matched within tolerance (observed max absolute error 0.0) |

Do not treat an untested backend as supported. See `ROADMAP.md` and
`DEVELOPMENT_LOG.md` for the exact verification boundary.

## Layout

```
bridge/include/odintorch.h   Public C ABI (opaque handles, no C++ types)
bridge/src/odintorch.cpp     C++ bridge over LibTorch/ATen and its exception boundary
bridge/tests/smoke.c         Pure C consumer smoke test
torch/                       Odin package `torch`: native API and C declarations
futhark/                     Odin package `futhark`: generated kernel bindings and tensor adapters
kernels/vector_ops.fut       Futhark kernels (vector_add, saxpy)
tests/odin/main.odin         Semantic, autograd, Futhark and numerical tests
tests/python/check_reference.py  PyTorch reference comparison
scripts/build.sh             Build bridge, Futhark library and Odin test binary
scripts/test.sh              Build and run every check
```

## Prerequisites

The tested toolchain is:

- Linux x86_64 (Ubuntu 24.04 in the recorded run)
- LibTorch **2.7.1+cpu**, cxx11 ABI
  (`libtorch-cxx11-abi-shared-with-deps-2.7.1+cpu.zip`)
- PyTorch **2.7.1+cpu** in the Python environment used for reference checks
- Odin **dev-2026-12** (`nightly:709b1cf`)
- Futhark **0.30.1**
- A C++17 compiler (GCC 13.3 in the recorded run), CMake, Ninja or Make
- `clang` on `PATH` for Odin's linker/assembler step on Linux
- `cc` for compiling the generated Futhark C code

The bridge is tied to the LibTorch version and C++ ABI used to build it.
Rebuild the bridge when you change LibTorch.

Set `LIBTORCH_ROOT` to the extracted LibTorch directory (the one containing
`lib/libtorch.so` and `include/`).

## Build and test

```bash
export LIBTORCH_ROOT=/path/to/libtorch
export ODIN=/path/to/odin
export FUTHARK=/path/to/futhark
export CMAKE=/path/to/cmake
export PYTHON=/path/to/python-with-torch

./scripts/test.sh
```

`scripts/test.sh` performs four checks in order:

1. Build the C++ bridge and the C ABI smoke executable with CMake.
2. Generate and compile `libodintorch_kernels.so` from `kernels/vector_ops.fut`.
3. Build and run the Odin tests.
4. Compare the Odin test's `RESULT` records with PyTorch reference values.

To build without running tests, use `./scripts/build.sh`. Build products go to
`build/` and are ignored by git. Set `FUTHARK_BACKEND=multicore` to compile the
Futhark kernels with Futhark's multi-threaded CPU `multicore` backend instead of
the sequential `c` backend.

## Small example

Place `example.odin` in a package of your choice:

```odin
package main

import "core:fmt"
import "odintorch:torch"

main :: proc() {
    x := torch.from_slice_f64([]f64{1, 2, 3, 4}, []i64{2, 2}, .F64, true)
    sq := torch.mul(x, x)
    loss := torch.sum_all(sq)
    torch.backward(loss)

    grad, ok := torch.grad(x)
    if !ok {
        panic("x received no gradient")
    }
    values := torch.to_f64_slice(grad)
    defer delete(values)
    fmt.println("loss:", torch.item_f64(loss))
    fmt.println("gradient:", values)

    torch.destroy(&grad)
    torch.destroy(&loss)
    torch.destroy(&sq)
    torch.destroy(&x)
}
```

Build it against the local collection and build tree (replace paths):

```bash
odin build example.odin \
  -collection:odintorch=/path/to/OdinTorch \
  -extra-linker-flags:"-L/path/to/OdinTorch/build/lib -Wl,-rpath,/path/to/OdinTorch/build/lib -Wl,-rpath,$LIBTORCH_ROOT/lib"
```

The `defer delete(values)` frees the Odin slice returned by `to_f64_slice`.
Every `Tensor` handle is released explicitly by `torch.destroy(&t)`;
double-destroy is safe because `destroy` clears the handle.

## Verification rules

- Do not claim zero-copy data exchange. Tensor/slice and Futhark boundaries copy
  explicitly.
- Do not claim complete LibTorch/ATen API coverage. This is a measured subset.
- Do not claim ROCm or CUDA support until a test on real hardware passes and is
  recorded in `DEVELOPMENT_LOG.md`.
- Do not add layer, token, transformer or activation abstractions by default.
  OdinTORCH is general scientific computing. CORV-US is a separate downstream
  project and does not define this library's abstractions.

## Documentation

- `AGENTS.md` — working rules and current state for coding sessions
- `ARCHITECTURE.md` — layers, ABI, ownership, autograd and Futhark data flow
- `ROADMAP.md` — completed baseline and next steps
- `DECISIONS.md` — architectural decision records
- `DEVELOPMENT_LOG.md` — environment, experiments, failures and test results

## License

Mozilla Public License 2.0. See `LICENSE`.
