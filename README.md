# OdinTORCH

OdinTORCH is an open-source, Odin-native computational framework for
general-purpose mathematical and scientific computing. Odin owns public tensor
identity, generation-checked ownership, semantic validation, provider
selection, and reverse-mode differentiation; LibTorch and Futhark act as
replaceable acceleration providers alongside a pure-Odin CPU reference provider.

## Verified CPU capabilities

| Area | Available operations |
| --- | --- |
| Core & Ownership | Generation-checked `Tensor_Id`/`Storage_Id` registry with chunked stable entry storage (pointers survive growth), configurable initial chunk capacities, native memory diagnostics, `retain`/`destroy`, centralized shape/stride/broadcast/axis/dtype validation |
| Providers | Separate storage capabilities and computational kernel capabilities; pure Odin `Native_CPU` (runs without LibTorch or Futhark), `LibTorch` (C ABI v1 primitive provider), Futhark (kernel-only provider executing beneath `Kernel_Provider_Ops` dispatch with validated owned kernel results, no artificial tensor storage; `c` and `multicore` CPU backends with independently spawned worker containment and bounded deadlines on all supported Futhark paths), plus the minimal independent F32 `minimal_vector_add` kernel-only provider in `providers/minimal_kernel` |
| Tensors | F32, F64, I64 and I32 creation, metadata, typed copies and scalar access; explicit integer scalar `add_scalar_i64`/`sub_scalar_i64`/`mul_scalar_i64` preserves tensor dtype (I32 scalar truncation and wrapping I32/I64 arithmetic, or floating conversion for float tensors); Native_CPU integer execution uses dtype-specific exact integer paths (including exact I64 above 2^53, wrapping overflow, reductions, indexing, comparisons and matrix multiplication) |
| Layout and indexing | Clone, detach, reshape, transpose, contiguous layout, dtype conversion, slicing and index selection |
| Math | Tensor and scalar arithmetic, matrix multiplication, unary functions, sums, means, global min/max and per-dimension argmax (including rank-0 scalar dims) |
| Autograd | Odin-owned reverse-mode graph across `Native_CPU` and `LibTorch`, with no public delegation to LibTorch autograd; implicit/explicit same-provider gradient seeds, `retain_graph`, `create_graph` (higher-order `exp(x)` and `x^3`), `retain_grad`, `zero_grad`, `clear_grad`, `no_grad`, and Futhark-backed tracked tensor adapters |
| Error handling | Panicking wrappers and recoverable `try_*` operations for tensors and all Futhark kernels/adapters |

Only CPU device index 0 is available. CUDA and ROCm requests fail explicitly
with no CPU fallback.

## Build and test

Primary Perl-controlled TAP verification entry point (runs comparator
self-tests, independently specified observation inventories, Futhark `c` and
`multicore`, pure-Odin `native` without LibTorch/Futhark, differential provider
equivalence, analytical math, metamorphic invariants, CTest, contract suite,
OOM fault injection, the architectural convergence regression suite, and the adversarial suite for OT-001..OT-005, kernel dispatch/minimal provider, integer scalar promotion, registry shutdown stale handles and Futhark worker transmission isolation):

```bash
export LIBTORCH_ROOT=/path/to/libtorch
export ODIN=/path/to/odin
export FUTHARK=/path/to/futhark
export PYTHON=/path/to/python-with-torch

perl tests/run.pl --backend all
perl tests/convergence/run.pl   # focused requirements 1-7 regression suite
perl tests/adversarial/run.pl   # OT-001..OT-005, kernel-provider, scalar, shutdown and worker regressions
```

Pure-Odin native suite alone (no LibTorch, no Futhark):

```bash
perl tests/run.pl --backend native
```

Individual scripts remain available: `./scripts/build.sh`, `./scripts/test.sh`,
`FUTHARK_BACKEND=multicore ./scripts/test.sh`, `ctest --test-dir build/cmake --output-on-failure`,
and `tests/contracts/run.sh all`. See [the development log](DEVELOPMENT_LOG.md)
for verified results.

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
| Futhark slice results and `try_*` error strings | `delete(result)` with the allocating Odin allocator |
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
