# OdinTORCH

OdinTORCH is a CPU tensor library for scientific computing in Odin. It uses
LibTorch and ATen for tensor operations and reverse-mode differentiation,
and Futhark for four F32 kernels. Tensor handles and data copies have explicit
owners.

## CPU baseline

| Area | Available operations |
| --- | --- |
| Tensors | F32, F64, I64 and I32 creation, metadata, typed copies and scalar access |
| Layout and indexing | Clone, detach, reshape, transpose, contiguous layout, dtype conversion, slicing and index selection |
| Math | Tensor and scalar arithmetic, matrix multiplication, unary functions, sums, means, global min/max and per-dimension argmax |
| Autograd | Backward passes with implicit or explicit gradients, graph retention, leaf and retained non-leaf gradients, accumulation, zeroing, clearing and a no-grad guard |
| Futhark | Vector addition, SAXPY, row sums and matrix multiplication via the sequential `c` or parallel `multicore` backend |
| Error handling | Panicking wrappers and eight recoverable [`try_*` operations](ARCHITECTURE.md#error-model) |

Only CPU device index 0 is available. The bridge rejects CUDA and ROCm
requests. Futhark adapters copy data and produce tensors outside the LibTorch
autograd graph. The [autograd notes](ARCHITECTURE.md#autograd) cover the
verified second derivative of a scalar cubic and how to release gradient
references after using `create_graph`.

## Build and test

The verified Linux x86-64 toolchain uses Odin dev-2026-12
(`nightly:709b1cf`), Futhark 0.30.1, LibTorch 2.7.1+cpu with the C++11 ABI
and Python 3.12 with PyTorch 2.7.1+cpu. Install a C compiler, a C++17 compiler,
CMake 3.20 or newer, Make or Ninja, and Clang on `PATH` for Odin linking.

Run from the repository root with the Python environment active. The CPU
PyTorch wheel includes the headers, libraries and CMake configuration for
LibTorch. Alternatively, set `LIBTORCH_ROOT` to the root of the matching
standalone LibTorch distribution.

```bash
export PYTHON="$(command -v python3)"
export LIBTORCH_ROOT="$("$PYTHON" -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')"

./scripts/test.sh
ctest --test-dir build/cmake --output-on-failure
FUTHARK_BACKEND=multicore ./scripts/test.sh
```

`./scripts/build.sh` builds the bridge, C smoke executable, generated Futhark
library and Odin test binary in `build/`. Override tool paths with `ODIN`,
`FUTHARK`, `CMAKE` and `CC` as needed. Reconfigure with a fresh CMake build
directory when changing LibTorch to avoid cached paths.

Each `scripts/test.sh` run builds the selected backend, runs the C smoke test and Odin
suite, then checks 38 numerical cases against PyTorch. Both backends use the
same output paths, so run them sequentially. CTest runs the C smoke test
and an independent finite comparison test. Run `tests/contracts/run.sh all`
after each build to check the original smoke comparator, C ABI and Odin
controls. The original comparator still misses NaN mismatches. See the
[development log](DEVELOPMENT_LOG.md) for results and toolchain details.

## Example

Save this as `example.odin` in the repository root after building.

```odin
package main

import "core:fmt"
import "odintorch:torch"

main :: proc() {
    x := torch.from_slice_f64([]f64{1, 2, 3, 4}, []i64{2, 2}, requires_grad = true)
    defer torch.destroy(&x)
    sq := torch.mul(x, x)
    defer torch.destroy(&sq)
    loss := torch.sum_all(sq)
    defer torch.destroy(&loss)
    torch.backward(loss)

    grad, ok := torch.grad(x)
    if !ok {
        panic("x received no gradient")
    }
    defer torch.destroy(&grad)
    values := torch.to_f64_slice(grad)
    defer delete(values)
    fmt.println("loss:", torch.item_f64(loss))
    fmt.println("gradient:", values)
}
```

```bash
"${ODIN:-odin}" run example.odin -file \
  -collection:odintorch="$PWD" \
  -extra-linker-flags:"-L$PWD/build/lib -Wl,-rpath,$PWD/build/lib -Wl,-rpath,$LIBTORCH_ROOT/lib"
```

The sum of squares is 30 and the gradient in row-major order is
`[2, 4, 6, 8]`.

## Ownership

| Result | How to release it |
| --- | --- |
| Each returned tensor, including a successful `grad` | `torch.destroy(&t)` |
| `torch.shape`, typed slice copies and Futhark slice results | `delete(values)` with the allocating Odin allocator |
| Nonempty `try_*` error string | `delete(err)` with the allocating Odin allocator |
| `futhark.create_context()` | `futhark.destroy_context(&ctx)` |

Assigning a tensor or context copies its handle. Destroying one alias leaves
the others dangling. Repeated destruction is safe only on the cleared
variable. Use `torch.clone` for independent tensor storage. Odin slices and
owned error strings use `context.allocator`. Keep that allocator alive until
you release them. The native libraries manage their own storage.

## Further reading

- [Architecture and API](ARCHITECTURE.md)
- [Decisions](DECISIONS.md)
- [Roadmap](ROADMAP.md)
- [Contributor guidance](AGENTS.md)
- [Mozilla Public License 2.0](LICENSE)
