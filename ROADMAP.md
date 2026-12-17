# OdinTORCH roadmap

## Completed architectural convergence (2026-12-17)

- **Odin-owned core (`core/core.odin`)**: generation-checked `Tensor_Id` and
  `Storage_Id` registries, `retain`/`release` refcounting, and centralized
  semantic validation (shapes, strides, broadcasting, axis normalization with
  rank-0 scalar semantics, dtype promotion, device checks).
- **Provider interchangeability (`core/native_provider.odin`, `torch/`, `futhark/`)**:
  pure-Odin `Native_CPU` reference provider runnable without LibTorch or
  Futhark, `LibTorch` provider via C ABI v1, and Futhark `c`/`multicore`
  providers with disposable-subprocess OOM containment.
- **Odin-owned differentiation (`core/autograd.odin`)**: reverse-mode graph,
  `create_graph` higher-order derivatives (`exp(x)`, `x^3`), `retain_graph`,
  `retain_grad`, `zero_grad`, `clear_grad`, `no_grad`, explicit gradient seed
  validation, and Futhark-backed tracked operations (`(x+x)x` -> `12`).
- **Perl-owned verification (`tests/run.pl`)**: TAP suite with PyTorch
  oracle serialization (`tests/python/emit_oracle.py`), analytical math,
  metamorphic invariants, differential provider checks, comparator self-tests,
  and OOM fault injection.

## Remaining research and next steps

1. **Broaden compound & provider operations**: add `var`/`std`, gather/scatter,
   and `Bool`/`F16`/`BF16`/complex dtypes using Odin-owned semantics.
2. **Forward-mode AD**: evaluate dual-number / forward-mode differentiation in
   `odintorch:core`.
3. **Futhark expansion**: expand rank/dtype coverage and evaluate Futhark GPU
   backends only after GPU hardware validation.
4. **ROCm/HIP & CUDA validation**: blocked on real GPU hardware and matching
   LibTorch GPU builds; keep rejecting GPU requests without CPU fallback.
