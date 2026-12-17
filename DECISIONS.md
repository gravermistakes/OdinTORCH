# OdinTORCH Decisions

Architecture Decision Records (ADRs) for choices that shape the code. Each
record states context, decision, alternatives and consequences. The original decisions date to
2026-12-15. Updates through 2026-12-17 reflect the current CPU baseline.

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

**Consequences.** Each tensor result requires a heap-allocated `ot_tensor`.
New operations need a C declaration, a C++ implementation and Odin bindings.
Odin code depends only on the C interface, which covers a subset of LibTorch.

## ADR-002: Owned opaque handles with explicit destruction

**Status:** Accepted.

**Context.** Odin has manual memory management and no exceptions. LibTorch
tensors use C++ RAII and intrusive reference counting. Tensor results sometimes
share storage internally (views), and autograd keeps graph state alive.

**Decision.** `ot_tensor` is an opaque heap wrapper containing one
`torch::Tensor`; Odin's `Tensor` owns exactly one `ot_tensor*`. Each tensor
result gets a new handle. Operations borrow their inputs. The caller releases
handles with `ot_tensor_free` via `torch.destroy(&t)`. `destroy` clears the
handle so repeated calls on the same variable are safe. Assignment only
copies the pointer. Destroying two aliases would double-free the wrapper.

**Alternatives considered.**

- Odin finalizers/GC-managed handles: rejected for the baseline because hidden
  lifetime would conflict with Odin's explicit style and make native cleanup
  timing unclear.
- Value-struct copy semantics that clone on assignment: rejected because it
  would silently copy large tensors and diverge from normal tensor libraries.

**Consequences.** Users must release every owned handle. Returned shapes,
typed copies, Futhark result slices and nonempty Odin errors belong to the
caller and use `context.allocator`. Views can share native storage. Inputs
remain valid after producing an output.

## ADR-003: Thread-local errors and recoverable wrappers

**Status:** Accepted. Extended with `try_*` wrappers on 2026-12-16 and Odin-owned provider errors on 2026-12-17.

**Context.** LibTorch reports many failures via C++ exceptions. Odin callers
need diagnostics that survive the return across the C ABI.

**Decision.** Fallible bridge operations clear the thread-local error on
entry and translate exceptions to a message plus `NULL`, `false` or `-1`.
A static fallback covers failure to store the message. Read `ot_last_error()`
before the next operation. Cleanup with `ot_tensor_free` preserves the error.
Default Odin wrappers panic on errors. Selected `try_*` wrappers copy
diagnostics into caller-owned strings so subsequent calls cannot invalidate
them. If the copy itself fails, panic to avoid reporting success.

**Alternatives considered.** Per-call error out-parameters would add a
parameter to every binding. Sentinels alone would lose LibTorch diagnostics.

**Consequences.** Check `ot_last_error()` when a sentinel can also indicate
success. For example, a leaf without a gradient or an unretained non-leaf
returns `NULL` from `ot_tensor_grad` with a clear error. Retained non-leaf
gradients follow the same handle ownership rules as leaf gradients.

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
  stable part of ABI v1. The tests check backend availability and ROCm
  rejection on the CPU build.

**Consequences.** No GPU functionality is delivered yet. Enabling ROCm requires
recording hardware/software versions, adding verified backend queries and
transfers, validating autograd/numerics against PyTorch ROCm, and updating the
project documentation.

## ADR-005: Futhark CPU backends with explicit copies

**Status:** Accepted.

**Context.** Futhark kernels need to be callable from Odin and exchange data
with LibTorch tensors. Zero-copy sharing is not demonstrated, and Futhark 0.30.1
offers several backends with different runtime requirements.

**Decision.** Keep Futhark source in `kernels/vector_ops.fut`. At build time run
`futhark c --library` or `futhark multicore --library` and compile the C into
`libodintorch_kernels.so`. Bind the generated library API directly in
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
- Generate Odin bindings automatically from headers. The four entry points
  and their runtime functions are small enough to bind by hand for now.

**Consequences.** Both CPU backends use the same Odin interface for 1-D
and 2-D F32 arrays. Crossing the tensor boundary incurs explicit copies, but
tensor adapters participate in Odin-owned differentiation through core graph
nodes on the input tensor's provider. Every supported Futhark path executes
through disposable worker containment (ADR-012). Rebuilding requires Futhark
because generated sources stay outside version control.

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

**Decision.** Record the original toolchain for reproducibility. The build
scripts rely on the caller to select compatible tools.

- LibTorch 2.7.1+cpu, cxx11 ABI, from
  `https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip`
- PyTorch 2.7.1+cpu (Python 3.12 used for validation)
- Odin dev-2026-12 (`nightly:709b1cf`)
- Futhark 0.30.1
- GCC 13.3.0 for C/C++, Clang 18.1.3 for Odin's Linux link step, CMake 4.5.1

The 2026-12-17 run also verified the LibTorch distribution bundled in the
matching PyTorch wheel with GCC 14.2 and Clang 19.1.7.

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

## ADR-009: Preserve graph state on invalid inputs and separate gradient clearing

**Status** Accepted 2026-12-17.

**Context.** A broadcastable gradient with the wrong shape can change
accumulated gradients and consume the graph. A gradient created with
`create_graph` can itself hold references back to its leaf.

**Decision.** Require exact shape equality before starting backward. Reject
disabling gradients on a non-leaf and leave its graph intact. Provide
`ot_tensor_clear_grad` and `torch.clear_grad` as additive operations in ABI v1.
They release the stored gradient reference without modifying the derivative
tensor. Existing independently owned gradient handles remain usable.

**Alternatives and consequences.** Changing `zero_grad` to drop the reference
would break callers relying on the buffer remaining available. Keep both
operations and require callers to clear references after creating a gradient
graph. Clients using the new symbol need a rebuilt bridge.

## ADR-010: Odin owns tensor identity, semantics, and differentiation; providers accelerate primitives

**Status:** Accepted 2026-12-17. Supersedes the LibTorch-centric ownership and autograd assumptions in ADR-001/ADR-002.

**Context.** Binding Odin directly to LibTorch as the sole owner of tensor
identity, shape validation, and autograd caused silent graph detachment across
Futhark kernels (CI01), stale handle aliasing hazards (CI06), and inconsistent
axis validation (CI05).

**Decision.** Odin owns public `Tensor` identity, logical shape/rank/dtype/strides,
generation-checked storage lifetimes, semantic validation, provider selection,
and the reverse-mode differentiation graph. LibTorch and Futhark are
replaceable acceleration providers behind explicit provider contracts, alongside
a pure Odin CPU reference provider.

**Consequences.** Public mathematical meaning is independent of whichever
provider executes an operation. Providers can be swapped and differentially
tested. Unsupported tracked operations reject tracked inputs rather than
silently detaching.

## ADR-011: Perl owns verification orchestration and assertions; Python is oracle-only

**Status:** Accepted 2026-12-17. Supersedes ADR-007's Python-owned comparison assertions.

**Context.** Having `tests/python/check_reference.py` own test pass/fail
decisions coupled verification authority to PyTorch and left non-PyTorch checks
(analytical math, metamorphic invariants, fault injection, provider
equivalence) fragmented.

**Decision.** Perl (`tests/run.pl`) is the primary verification authority using
TAP (`Test::More`). Python is restricted to running PyTorch as an external
oracle and serializing its observations.

**Consequences.** Mathematical correctness is checked independently via
analytical fixtures, metamorphic properties, differential provider checks, and
fault injection, in addition to PyTorch oracle comparison.

## ADR-012: Subprocess containment for Futhark 0.30.1 unchecked allocations

**Status:** Accepted 2026-12-17. Extends ADR-005. Strengthened by ADR-014
(independently spawned worker, bounded deadlines, checked waitpid/cleanup).

**Context.** Inspection of Futhark 0.30.1's generated C runtime
(`build/generated/odintorch_kernels.c`) shows unchecked `malloc`/`calloc`/`realloc`
calls and `assert((*out = ...) != NULL)` in entry points. On allocation
failure, the generated library aborts the process rather than returning a
recoverable error (CI02).

**Decision.** Isolate every supported Futhark kernel execution path —
`vector_add`, `saxpy`, `row_sum_2d`, `matmul_2d`, and all ordinary tensor
adapters — behind a disposable worker subprocess that creates its own Futhark
context. Worker abort, signal, allocation failure, or short write is caught via
process exit status and reported as an explicit OdinTORCH error beginning
`Futhark: isolated worker`. Each path exposes a recoverable `try_*` wrapper;
normal wrappers panic with the contained error. `try_vector_add_isolated`
remains a compatibility alias, not the extent of containment.

**Consequences.** Futhark's C and multicore backends remain usable without
modifying generated C sources, allocation-failure behavior is defined for all
supported paths, and OOM fault injection verifies every kernel and tensor
adapter without crashing the caller process.

## ADR-013: Unified provider contract and Odin-owned LibTorch differentiation

**Status:** Accepted 2026-12-17. Extends ADR-010 and supersedes any direct
public LibTorch metadata or autograd delegation in ADR-001/ADR-002.

**Context.** Even after introducing `Native_CPU`, the public LibTorch path
still delegated shape/rank/dtype/device queries, gradient-mode policy, and
autograd lifecycle to LibTorch's C++ operations. That split semantics between
providers and let LibTorch autograd own differentiation on that path.

**Decision.** Define a common Odin-owned execution interface in
`core/provider.odin` (`Exec_Request`, `Provider_Ops`, provider registry,
contract validation) and route all public operations through semantic
primitives in `core/ops.odin`. `core/native_provider.odin` registers the pure
Odin provider and `torch/libtorch_provider.odin` registers a LibTorch provider
that implements only primitive execution, byte copy and zero mutation beneath
that contract. LibTorch tensors are created without autograd tracking; public
metadata, validation, layout, broadcasting, device policy, forward graph
construction, reverse-mode backward, seeds, and gradient lifecycle are owned
by Odin in all cases. Additive ABI v1 `ot_tensor_zero_data` supports
provider-neutral in-place gradient zeroing.

**Alternatives considered.** Keep LibTorch autograd for tracked LibTorch
tensors and special-case Odin graph nodes only for Futhark: rejected because it
leaves two differentiation semantics and fails unified-provider parity.

**Consequences.** LibTorch and Native_CPU share one public semantic and
differentiation path and can be differentially verified. The public LibTorch
path invokes no forbidden metadata or autograd ABI symbols; a regression shim
(`tests/convergence/forbid_abi.c`) enforces this. New provider capabilities
must be expressed as primitive operations plus Odin-owned semantics rather
than provider policy calls.

## ADR-014: Adversarial corrections OT-001..OT-005 and storage/kernel provider split

**Status:** Accepted 2026-12-17. Extends ADR-005, ADR-010, ADR-012 and ADR-013.

**Context.** Independent adversarial review of `875807b` found five defects:
Native_CPU integer arithmetic passed through f64; the registry relied on a
65,536-entry reserve instead of pointer stability under growth; provider
contract validation compared metadata registered from the request against that
same request instead of actual provider output; Futhark containment used
in-process `fork` with unbounded pipe reads and an unchecked `waitpid`; and
`Observations.pm` coerced tokens with `0 + $_` without lexical validation,
losing exact large-integer comparisons. Futhark also shared one conflated
capability type with tensor storage providers, forcing kernel-only providers
to look like tensor frameworks.

**Decision.**
- **OT-001:** Native_CPU uses dtype-specific integer read/write/copy and
  two's-complement wrapping paths for binary add/sub/mul, neg/abs, matmul,
  sum_all, sum_dim, min/max/argmax comparisons and index_select. Integers are
  never converted through f64 on these paths; i32 reductions promote to i64 and
  i32 matmul remains i32. Failing probes compare boundary values, exact I64
  values above 2^53 and overflow results against independently specified
  expectations on both Native_CPU and LibTorch.
- **OT-002:** Registry entries live in fixed-size heap-allocated chunks
  referenced by a dynamic array of chunk pointers, with free lists and
  generation increments for slot reuse. Growth adds chunks without moving
  entries. `registry_configure_initial_capacities` supports deliberately small
  chunk capacities before first use, `registry_memory_stats` reports chunk,
  capacity, live-entry and allocated-byte counts, and `registry_shutdown`
  releases chunks. A native probe verifies pointer stability across growth and
  uses `core:mem.Tracking_Allocator` to verify zero bad frees and full memory
  return.
- **OT-003:** `Actual_Output_Metadata` plus `Provider_Ops.inspect_output`
  independently verify actual provider output against Odin-owned expectations
  after the registered metadata check. LibTorch implements the
  verification-only ABI `ot_tensor_inspect_metadata` returning actual
  `torch::Tensor` shape/strides/offset/numel/dtype/device; this record never
  populates registry metadata or public semantics. The native inspector checks
  backing storage byte counts and view bounds. `prim_contiguous` preserves a
  nonzero offset for already-contiguous input, while clone and `to_dtype`
  produce compact offset-zero contiguous output so actual backend layout
  matches Odin-owned layout expectations.
- **OT-004:** Futhark kernels execute in the independently spawned
  `odintorch_futhark_worker` executable via `posix_spawn` (no in-process
  `fork`), using a versioned framed binary protocol over bounded non-blocking
  pipes with an `OT_FUTHARK_TIMEOUT_MS` monotonic deadline (default 10000 ms,
  max 600000 ms). Timeout or protocol failure sends SIGKILL; every `waitpid`
  result and EINTR/NOHANG path is checked, the worker is reaped and all pipe
  descriptors are closed deterministically. Fault-injection shims target the
  worker via `OT_FUTHARK_WORKER_PROCESS=1`; probes verify normal execution,
  timeout containment, repeated cleanup and multithreaded execution without
  fork deadlock.
- **OT-005:** `Observations.pm` validates every numeric token lexically before
  conversion: strict integer tokens with i32/i64 range checks for integer
  RESULT dtypes, strict decimal/exponent/nan/inf tokens for floating dtypes,
  and valid numeric tokens for OBS records. Integer RESULT values are kept as
  canonical decimal strings; `Observations::compare_observations` owns exact
  canonical-string integer comparison and rejects malformed observations with
  no numeric-coercion warnings.
- **Capability separation:** `Storage_Capabilities` (storage name/backend,
  dtype support, byte copy, mutate-zero) and `Kernel_Capabilities` (provider
  id, dtype support, elementwise/scalar/matmul/reduction/vector_add/saxpy/
  row_sum, grad, failure isolation) are distinct contracts. `Provider_Ops`
  exposes both; `Kernel_Provider_Ops` plus `register_kernel_provider` and
  `kernel_provider_capabilities_for` form a separate kernel-only registry.
  Futhark registers as kernel provider `"futhark"` with no storage callbacks;
  future BLAS, LAPACK, ROCm and CUDA integrations can use the kernel registry
  without implementing artificial tensor storage.

**Consequences.** `tests/adversarial/run.pl` is invoked as the final subtest
of `tests/run.pl` and can also run standalone. Registry growth no longer
invalidates entry pointers; provider verification distinguishes metadata
acceptance from actual output ownership; Futhark containment has bounded
deadlines and deterministic cleanup; observation parsing and integer
comparison are exact; and kernel-only providers have a first-class contract
independently of tensor storage.

## ADR-015: Kernel execution contract, worker edge hardening, integer scalar promotion and registry shutdown

**Status:** Accepted 2026-12-17. Extends ADR-002, ADR-012, ADR-014.

**Context.** ADR-014 separated kernel capabilities from tensor storage
capabilities but `Kernel_Provider_Ops` still only registered capability
metadata and exposed no execution entry point. Futhark adapters continued to
copy data and record Futhark-specific result helpers outside a common dispatch
contract. Futhark worker transmission did not explicitly ignore SIGPIPE and
inherited pipe endpoints lacked close-on-exec, so a worker terminating during
transmission or concurrent worker creation could terminate the parent or leak
peer descriptors. Integer tensor/scalar arithmetic had no explicit exact
integer scalar path, and `registry_shutdown` freed chunks while live tensors
and graph references still held provider storages and owned allocations.

**Decision.**
- **Kernel execution contract:** `Kernel_Provider_Ops` carries `provider_id`,
  capabilities and `execute`. `Kernel_Request` contains `Kernel_Op`
  (`Vector_Add`, `Saxpy`, `Row_Sum`, `Matmul`), raw input byte slices and
  dimensions, alpha, output shape/dtype/device. `Kernel_Result` contains
  independently reported actual metadata and owned `data` bytes.
  `kernel_dispatch` validates provider id, capability, request counts and
  dimensions, invokes `execute`, validates result metadata and byte count
  against the request, copies result bytes to an owned slice, and destroys the
  result. `register_kernel_provider` rejects a null `execute`. Generic Odin
  operations `core.op_kernel_vector_add`/`saxpy`/`row_sum`/`matmul` dispatch
  through this contract, create output tensors through the input storage
  provider, and attach Odin-owned gradient nodes. A minimal independent
  provider in `providers/minimal_kernel` registers `minimal_vector_add` with
  only F32 `Vector_Add` and no storage callbacks. Futhark implements
  `futhark_execute_kernel` and its slice and tensor adapters execute beneath
  the common dispatch contract.
- **Worker transmission and descriptor isolation:** `isolated_execute`
  establishes SIGPIPE ignore before worker communication. All four request and
  response pipe endpoints receive `FD_CLOEXEC` immediately after creation.
  Failing probes verify parent survival when the worker dies mid-transmission,
  contained errors, and that concurrent workers observe no peer descriptors.
- **Explicit integer scalar semantics:** public `add_scalar_i64`,
  `sub_scalar_i64` and `mul_scalar_i64` preserve integer tensor dtype, cast
  the scalar to I32 when needed, and use wrapping add/sub/mul; floating
  tensors preserve their dtype with the scalar converted to that floating
  dtype. Floating scalar operations on integer tensors still promote to F32.
  Native_CPU uses exact integer paths; the LibTorch bridge explicitly casts
  the scalar to the tensor dtype before ATen arithmetic. Precision and provider
  parity are checked against independently written expected observations.
- **Registry shutdown cleanup and stale handles:** `registry_shutdown`
  repeatedly releases all remaining live tensors (consuming graph-held
  references and unlinking nodes), then releases remaining orphan storages
  with their native/owned resources, and finally frees chunks and free lists.
  Monotonic registry generation serials survive shutdown and
  reinitialization, so stale tensor and storage handles are rejected even
  when slot indices are reused. Tracking-allocator probes verify memory return
  and stale-handle behavior.

**Consequences.** Kernel providers now execute real computation through one
validated contract rather than only advertising capabilities. Futhark remains
kernel-only while executing beneath that contract. Worker failures during
transmission and concurrent spawns are contained and isolated. Integer scalar
precision is explicit and identical across Native_CPU and LibTorch. Registry
shutdown is deterministic and stale handles cannot alias new entries.
`tests/adversarial/run.pl` covers these behaviors as nine subtests.
