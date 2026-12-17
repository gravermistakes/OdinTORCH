# OdinTORCH Roadmap

Last updated: 2026-12-15. Only checked items were actually verified. Details and
measured results are in `DEVELOPMENT_LOG.md`.

## Initial development charter — status

1. **Investigate existing LibTorch C ABI coverage — done for LibTorch
   2.7.1+cpu.** Measured exported symbols and headers. Finding: the general API
   is C++ (mangled `at::` symbols, no legacy `TH*Tensor_*` C exports). A stable
   C ABI exists only as the AOTInductor `aoti_torch_*` shim for selected ATen
   operations; it lacks general autograd management. See ADR-001.
2. **Identify functionality requiring a minimal C++ bridge — done.** The
   bridge covers opaque handle lifetime, exception-to-error translation,
   factory/query/device/dtype mapping, general autograd (`backward`, leaf
   `grad`, zeroing), and the Futhark adapter's tensor copies.
3. **Establish tensor creation, manipulation and destruction from Odin —
   done (baseline subset).** Creation, metadata, typed copies, clone/detach,
   reshape, transpose, contiguous, dtype/device conversion, math, reductions
   and explicit idempotent destruction are implemented and tested. This is not
   complete ATen coverage.
4. **Implement automatic differentiation interoperability — done (reverse-mode
   baseline).** Scalar `backward`, vector-Jacobian `backward_with_grad`, leaf
   `.grad()`, accumulation and `zero_grad` work and match PyTorch. Higher-order
   gradients, forward-mode AD, non-leaf retained grads and `retain_graph` are
   not implemented.
5. **Establish CPU and ROCm execution — CPU done; ROCm not established.**
   CPU builds and all baseline tests pass. This environment has no AMD GPU and
   no ROCm LibTorch build. `Device_Kind.ROCM` and CUDA requests are explicitly
   rejected; no fallback or compatibility claim is made.
6. **Integrate Futhark-generated libraries — done (CPU C backend, two 1-D F32
   kernels).** `vector_add` and `saxpy` are generated at build time, linked as
   a shared library, called from Odin, and adapted to/from tensors via explicit
   copies. Multi-dimensional arrays, more kernels and GPU Futhark backends are
   future work.
7. **Investigate GPU memory sharing and synchronization — not started.**
   Blocked on real GPU hardware and a verified GPU LibTorch build. No zero-copy
   claim exists.
8. **Validate numerical correctness through reproducible tests against
   PyTorch — done for the CPU baseline.** 21 cases match PyTorch 2.7.1+cpu
   (observed max float absolute error 0.0; integer case exact); C ABI smoke
   test passes. This does not validate GPU paths or the full API.

## Next steps

Priority order, subject to available hardware:

1. **GPU validation (ROCm/HIP first per charter).** On a machine with an AMD
   GPU and a matching ROCm LibTorch build:
   - record exact GPU, driver, ROCm and LibTorch versions;
   - add backend availability/count/name queries instead of hard-coded CPU-only
     errors;
   - implement device transfer, tensor creation on device, and copy-back;
   - verify autograd and numerical correctness against PyTorch ROCm;
   - investigate and measure streams, synchronization and allocator behavior;
   - only then write down what memory sharing exists (and what does not).
2. **CUDA parity** if an NVIDIA environment becomes available, using the same
   verification discipline.
3. **Broader CPU scientific computing surface**, each op paired with tests:
   indexing/slicing and gather/scatter, additional reductions (min/max,
   variance/std, argmax), more linear algebra, complex dtypes, more dtypes
   (`I8`/`U8`/`Bool`/`F16`/`BF16`) with explicit dtype tests, and tensor
   printing/inspection helpers if useful.
4. **Autograd extensions**: explicit retain-graph/create-graph options,
   non-leaf retained gradients, gradient-free context/guard, and possibly
   forward-mode support. Do not hide graph lifetime.
5. **Futhark expansion**: 2-D/multi-dimensional array wrappers, more kernels
   (reductions, matmul), a richer shared build convention, and Futhark GPU
   backends only after GPU validation. Continue explicit-copy adapters until
   zero-copy is measured and proven safe.
6. **Recoverable Odin error API**: add result-returning wrappers alongside the
   current panicking defaults so library users can handle native errors without
   process termination.
7. **Robustness**: repeated-build checks, more error-path tests, leak checks
   and larger size/stride cases. Add unsupported-dtype and invalid-shape tests
   in Odin/C as the surface grows.
8. **Release hygiene**: document LibTorch version matrix and ABI rebuild rule,
   and consider packaging scripts once the API stabilizes.

## Explicit non-goals for now

- Layer, token, transformer, activation or forward-pass abstractions.
- Adopting CORV-US's research architecture inside OdinTORCH.
- Claiming zero-copy interoperability or complete API coverage.
- Silent fallback from GPU requests to CPU.
- Adding a backend, dtype or operation without a reproducible test or a clear
  "unverified" label in the documentation.
