# OdinTORCH roadmap

## Verified CPU baseline

- The C++ bridge exposes opaque tensor handles through C ABI version 1.
  [ADR-001](DECISIONS.md) records the LibTorch C API investigation.
- The Odin package supports four dtypes, explicit data copies, views,
  slicing, index selection, arithmetic, matrix multiplication and reductions.
  Eight `try_*` wrappers return recoverable errors.
- Reverse-mode autograd covers scalar losses, vector-Jacobian products,
  gradient accumulation and zeroing, retained non-leaf gradients, graph
  retention and a thread-local no-grad guard. The scalar cubic contract
  verifies gradient clearing and a second derivative.
- Futhark provides four F32 kernels with slice and tensor adapters for
  vectors and matrices. Both `c` and `multicore` run on the CPU.
- The C smoke test, Odin tests and 38 PyTorch reference cases pass with
  both backends. See [the development log](DEVELOPMENT_LOG.md) for the
  tested configurations and sanitizer results.

## Next steps

1. **ROCm/HIP validation.** On AMD hardware with matching LibTorch and
   PyTorch ROCm builds, record the GPU, driver and runtime versions. Implement
   backend queries, creation, transfers and copy-back. Verify numerics and
   autograd before investigating memory sharing, streams and synchronization.
2. **CUDA validation.** Apply the same checks on suitable NVIDIA hardware.
   Until verified, keep rejecting GPU requests without CPU fallback.
3. **CPU operations.** Consider gather/scatter, variance and standard
   deviation, more linear algebra and additional dtypes. Pair each extension
   with reproducible checks.
4. **Autograd.** Extend higher-order differentiation and graph lifetime
   checks beyond the scalar cubic to multiple inputs and repeated passes.
   Evaluate forward-mode AD separately.
5. **Futhark.** Extend rank and dtype coverage. Measure the cost of copies
   before considering shared storage. GPU kernels require backend validation.
6. **Error handling and robustness.** Expand recoverable wrappers and
   coverage of allocation failures, large shapes, strides and invalid input.
   Automate sanitizer checks.
7. **Packaging.** Document compatibility across additional LibTorch versions
   and consider installation helpers as the API stabilizes.

OdinTORCH focuses on general scientific computing. Layer, token, transformer,
activation and forward-pass abstractions and downstream CORV-US architecture
remain outside the baseline.
