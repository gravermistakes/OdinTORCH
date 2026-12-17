# OdinTORCH contract tests

Additive Linux CPU tests against 514fa1a9dda5413d7f438d9c5351ea7484bf64b9.
No changes to the normal build, smoke test, or production code. Run from the
repository root. Use the same environment variables as scripts/test.sh.

    tests/contracts/run.sh oracle
    ./scripts/build.sh
    tests/contracts/run.sh green
    tests/contracts/run.sh red
    tests/contracts/run.sh all

The first command needs only a C compiler, GNU-compatible linker and timeout.
It includes the real smoke comparator and discards unused native references.
Two deliberate mismatches must be counted. Their stderr is hidden on success.
A failure on the baseline was reproduced. A temporary finite-value check in
a scratch copy turned it green. No such fix is included here.

The remaining expectations are predictions until run with your native build.
Green and red are selection labels, never inverted assertions. A fixed build
should pass every mode. Exit 1 means test failure, 2 means setup or runtime
error. Timeout defaults to 60s per process. An Odin panic may appear as an
error. Run native for the 16 C ABI tests only, or odin for the Odin group.
Rebuild after every implementation change. Repeat with FUTHARK_BACKEND=multicore
set for the build step. Run scripts/test.sh as a separate baseline gate.

## Red targets

| Test | Required observation |
| --- | --- |
| smoke_comparator | Reject NaN against a finite reference while accepting exact and close values |
| nan_case, pos_inf, neg_inf, upper, lower | item_i64 returns false with a diagnostic for nonfinite values and both out-of-range boundaries |
| bad_seed | Reject [2,3] seed for [2,1] output before accumulation or graph consumption. Retry correctly on the same graph |
| nonleaf | Reject disabling gradients on a non-leaf, preserve the graph and its derivative |
| higher_order | New clear operation removes the gradient reference. The retained derivative can still be differentiated |

The last three specify proposed policy or API. Review them before adopting.
The seed policy follows Python PyTorch shape equality. The higher-order test
proposes bool ot_tensor_clear_grad(ot_tensor *), idempotent on a valid tensor.
It uses an ELF weak reference so the absent symbol fails just that case.
Adjust the declaration if a different public API is chosen. For x³ at x=3,
the first derivative is 27 and the second is 18. Clearing between passes
prevents accumulation. This tests observable semantics, not leak freedom.
Use a separately instrumented build to assess lifetime and allocation issues.

## Green controls

- boundaries checks both valid integer endpoints representable as doubles,
  including the largest double below 2^63, and signed truncation.
- good_seed establishes the accepted VJP and its analytical result.
- broadcast verifies gradients and singleton axes for both operands.
- strided combines caller-buffer independence, transpose, step slicing,
  contiguous export and the gradient scatter back to the original tensor.
- empty checks zero-length export and reduction over an empty dimension.
- view_lifetime destroys the original handle before reading the view.
- isolation checks thread-local errors and gradient mode with a fresh pthread.
- finite_difference compares autograd to independent scalar C math for
  x² sin(x) + exp(-x), using a centered difference at four inputs.
- odin_controls checks nested guards, zero-width reductions and contractions,
  a strided rectangular Futhark product, same-variable double destruction,
  recoverable invalid-handle handling and clone independence.

The suite never destroys a borrowed pointer or assumes a copied struct owns
a second native handle. It does not prescribe a policy for Futhark graph
detachment or force large allocations to exercise dimension arithmetic.
Add tests for those contracts when a checked shape helper and a deliberate
gradient-boundary API are available. The smoke oracle depends on private
test names and can be retired once the comparator has its own unit tests.
