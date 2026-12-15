# OdinTORCH Decisions

Architecture Decision Records (ADRs) for choices that shape the code. Each
record states context, decision, alternatives and consequences. Dates are
2026-12-15 unless noted.

## ADR-001: Hand-written C ABI boundary over LibTorch, not direct C++ FFI

**Status:** Accepted. Verified against LibTorch 2.7.1+cpu.

**Context.** LibTorch exposes its main API as C++ (`torch::Tensor`, ATen
functions, `torch::autograd`). A C ABI would make Odin integration independent
of C++ name mangling and compiler ABI, but LibTorch's shipped C surface is
limited.

**Investigation (LibTorch 2.7.1+cpu).**

- `libtorch_cpu.so` exports about 18,900 mangled `_ZN2at...` text symbols.
- No legacy `TH*Tensor_*` C symbols are exported and no general C tensor API
  headers are shipped.
- A stable C shim does exist for AOTInductor: `aoti_torch_*`. The core header
  `torch/csrc/inductor/aoti_torch/c/shim.h` declares 143 exports;
  `generated/c_shim_cpu.h` declares 133 and `generated/c_shim_cuda.h` declares
  140; `libtorch_cpu.so` exports 278 `aoti_torch_*` symbols. It targets
  AOTInductor compiled models, uses explicit error codes, and covers selected
  ATen ops plus tensor/error management. Its autograd surface is grad-mode
  control and selected low-level backward ops, not general leaf `.grad()` or
  arbitrary graph `backward()`.
- C++ exceptions cannot safely cross into Odin without a translation layer, and
  `torch::Tensor` is a C++ value type with reference-counted ownership.

**Decision.** Maintain a small hand-written C ABI in
`bridge/include/odintorch.h`, implemented in `bridge/src/odintorch.cpp`, with
opaque `ot_tensor` handles, fixed-width scalar parameters, thread-local error
strings and C++ exception translation. The C ABI is the source of truth for
the native interface; Odin declares it in `torch/c.odin` and wraps it in
`torch/torch.odin`.

**Alternatives considered.**

- Bind directly to mangled LibTorch C++ symbols from Odin: rejected because
  C++ ABI is unstable, types/templates do not map cleanly to C, and exceptions
  are not an Odin-friendly boundary.
- Use only the AOTInductor C shim: rejected as the general interface because it
  is designed for compiled inference models, only covers selected generated
  operations, and does not provide general autograd management. It may still be
  a source of ideas for signature stability (for example explicit error codes).
- Use Python/PyTorch as the backend: rejected because this is an Odin-native
  library over LibTorch, not Python embedding.

**Consequences.** Every native op costs an extra wrapper layer and a heap
`ot_tensor`, and new ops must be added in three places (header, C++ bridge,
Odin). In return, Odin never sees C++ types or mangled names, and all errors
cross one controlled boundary. The ABI only promises what this project tests,
not full LibTorch coverage.

## ADR-002: Owned opaque handles with explicit destruction

**Status:** Accepted.

**Context.** Odin has manual memory management and no exceptions. LibTorch
tensors use C++ RAII and intrusive reference counting. Tensor results sometimes
share storage internally (views), and autograd keeps graph state alive.

**Decision.** `ot_tensor` is an opaque heap wrapper containing one
`torch::Tensor`; Odin's `Tensor` owns exactly one `ot_tensor*`. Every creation
or operation returns a new handle and never consumes inputs. The caller releases
handles with `ot_tensor_free` via `torch.destroy(&t)`. `destroy` clears the
handle so repeated calls are no-ops in Odin.

**Alternatives considered.**

- Odin finalizers/GC-managed handles: rejected for the baseline because hidden
  lifetime would conflict with Odin's explicit style and make native cleanup
  timing unclear.
- Value-struct copy semantics that clone on assignment: rejected because it
  would silently copy large tensors and diverge from normal tensor libraries.

**Consequences.** Users must destroy every handle and free slices returned by
`to_*_slice`. Inputs remain valid after producing an output. Views may share
native storage, but the wrapper hides that detail and does not expose a
zero-copy ABI. Leaks are detectable in principle with native leak checks; no
automated leak check exists yet.

## ADR-003: Thread-local last error plus panicking Odin wrappers

**Status:** Accepted for the baseline.

**Context.** The C ABI must not let C++ exceptions cross the boundary, and
LibTorch reports most invalid shapes, dtypes and autograd misuse via exceptions.

**Decision.** Every C entry point catches `c10::Error`, `std::exception` and
unknown exceptions and stores a message in a `thread_local std::string`.
Functions return `NULL`/`false`/`-1` on failure. `ot_last_error()` exposes the
message, `ot_clear_error()` clears it, and each entry clears it at the start.
Odin wrappers panic with the native message on failure (`fail()`).

**Alternatives considered.**

- C-style error code out-parameters for every function: more verbose in Odin
  and less natural for a first API; can be added later without breaking the C
  ABI.
- Return sentinel values without messages: rejected because LibTorch messages
  are essential for diagnosing shape/dtype errors.

**Consequences.** A caught panic is not currently possible in the Odin API; a
future recoverable wrapper layer should expose result values. There is one
special case: `ot_tensor_grad` returns `NULL` and leaves the error empty when a
leaf has no gradient, so "no gradient" is distinguishable from "error".
Non-leaf `.grad()` is not exposed because LibTorch would warn and it is not
populated by default.

## ADR-004: CPU-first; reject GPU requests until ROCm is verified

**Status:** Accepted. ROCm/CUDA work remains open.

**Context.** The charter includes ROCm/HIP, but the available development
environment has no GPU (2 vCPU, CPU-only LibTorch 2.7.1+cpu, no ROCm runtime).
The charter expressly forbids claiming GPU compatibility without testing.

**Decision.** The ABI and Odin API reserve `Device_Kind.CUDA` and
`Device_Kind.ROCM`, but the bridge enables only CPU. `ot_device_available`
returns false for GPU kinds; `make_device` throws a clear error for GPU
requests and never silently falls back to CPU. `Device_Kind.ROCM` is a
placeholder for future work, not a supported backend.

**Alternatives considered.**

- Map ROCm to CUDA symbols speculatively and claim support: rejected. It would
  be unverified and likely wrong around runtime behavior, streams and
  availability. PyTorch's `DeviceType::HIP`/ROCm build details still need real
  testing.
- Omit GPU enums until hardware exists: rejected because the enum ids are a
  stable part of ABI v1 and documents the intended surface; tests explicitly
  assert rejection on the CPU build.

**Consequences.** No GPU functionality is delivered yet. Enabling ROCm requires
recording hardware/software versions, adding verified backend queries and
transfers, validating autograd/numerics against PyTorch ROCm, and updating all
five project documents.

## ADR-005: Futhark C backend with generated shared library and explicit copies

**Status:** Accepted.

**Context.** Futhark kernels need to be callable from Odin and exchange data
with LibTorch tensors. Zero-copy sharing is not demonstrated, and Futhark 0.30.1
has multiple backends (C, OpenCL, CUDA, HIP/Multicore variants) with different
runtime requirements.

**Decision.** Keep Futhark source in `kernels/vector_ops.fut`. At build time run
`futhark c --library` and compile the generated C into
`libodintorch_kernels.so`. Bind the generated server API directly in
`futhark/futhark.odin`. Tensor adapters copy tensor data to Odin slices, then
into Futhark arrays; outputs copy back through Odin slices and
`torch.from_slice_f32`. A `Context` owns both the Futhark config and context
until destruction.

**Alternatives considered.**

- Futhark GPU backends: rejected for the baseline because no GPU runtime exists
  here.
- Pass LibTorch memory pointers directly to Futhark (`futhark_new_raw_*`):
  rejected for now. It would be a provisional sharing experiment and requires
  proving strides, contiguity, allocator lifetime and synchronization. Current
  behavior is explicitly copied.
- Generate Odin bindings automatically from headers: not done; only two simple
  signatures are bound by hand, with exact C types checked by the build.

**Consequences.** The integration is easy to reason about and validates both
languages, at the cost of extra copies and a sequential C backend. Multi-array
dimensions and error cleanup are minimal. The generated code is not committed;
Futhark must be installed to rebuild kernels. Futhark outputs are not
differentiable through LibTorch autograd.

**Failed experiment fixed during baseline.** Freeing the Futhark config right
after `futhark_context_new` aborted:
`futhark_context_config_free: Assertion '!cfg->in_use' failed.` The generated
code sets `cfg->in_use = 1` in `futhark_context_new` and clears it only in
`futhark_context_free`. The Odin `Context` now retains the config and frees the
context first, then the config.

## ADR-006: Pin verified toolchain versions for reproducible baseline

**Status:** Accepted.

**Context.** The web's "latest" LibTorch path and newer PyTorch wheels change
over time. The project must record what was actually built and tested.

**Decision.** The baseline is pinned to:

- LibTorch 2.7.1+cpu, cxx11 ABI, from
  `https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip`
- PyTorch 2.7.1+cpu (Python 3.12 used for validation)
- Odin dev-2026-12 (`nightly:709b1cf`)
- Futhark 0.30.1
- GCC 13.3.0 for C/C++, Clang 18.1.3 for Odin's Linux link step, CMake 4.5.1

`scripts/build.sh` takes `LIBTORCH_ROOT`, `ODIN`, `FUTHARK`, `CMAKE` and `CC`
from the environment rather than hard-coding one machine's paths.

**Alternatives considered.** Track LibTorch "latest": rejected because probing
showed version availability is inconsistent (for example 2.7.1+cpu was
available while several newer CPU zip names returned 404), and the C++ ABI
must match the compiler/toolchain under test.

**Consequences.** Upgrading LibTorch is a deliberate change: rebuild the
bridge, rerun all checks, update the pinned versions and record results. Odin's
nightly version is recorded only as tested, not guaranteed compatible across
nightlies.

## ADR-007: RESULT records include shapes; PyTorch checker is independent

**Status:** Accepted.

**Context.** Early comparison showed all numeric values matched, but a checker
that only read values missed shape errors (flat data does not carry shapes).
Catching that difference is essential for tensor correctness.

**Decision.** Odin emits `RESULT <name> <dtype> <rank> <dims...> <count>
<values...>` lines. `tests/python/check_reference.py` parses them, checks the
`ODIN_TESTS_PASSED` marker, validates count against shape, reconstructs the
tensor with the reported shape and dtype, and compares against independent
PyTorch reference computations. Tolerances are `1e-5` for F32 and `1e-10` for
F64; integers must match exactly. The checker does not call the Odin library
directly.

**Alternatives considered.** Golden float dumps with no independent reference:
rejected because they could hide a wrong operation if the dump were generated
from the same implementation. Shape-free value lists: rejected after they
failed to detect shape mismatches in the first checker run.

**Consequences.** Tests are coupled in input definitions and operation order
between Odin and Python, but the reference computation runs in PyTorch. Adding
a numerical case requires editing both test files. The suite remains finite and
not exhaustive.

## ADR-008: Odin package layout and build collection

**Status:** Accepted.

**Context.** Odin resolves imports against collection roots. The library needs
names that read naturally from other projects and should not require generated
files to be committed.

**Decision.** Repository root acts as collection `odintorch` when building with
`-collection:odintorch=<repo>`. Packages are `odintorch:torch` (in `torch/`)
and `odintorch:futhark` (in `futhark/`). The native library names are
`odintorch` and `odintorch_kernels`, imported via `system:` links and resolved
with linker/rpath flags generated by the build script.

**Alternatives considered.** Put packages under a top-level `src/` or
`packages/`: unnecessary extra path nesting for now. Commit generated Futhark C
sources: rejected; they are large, toolchain-specific and reproducible from the
`.fut` source.

**Consequences.** Consumers must pass the collection flag and library/rpath
flags (documented in `README.md`). Future packaging can provide an install
helper without changing package names.
