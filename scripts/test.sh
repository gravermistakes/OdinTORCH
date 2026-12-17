#!/usr/bin/env bash
# Build everything, run the C ABI smoke test, run Odin tests, and compare the
# numerical outputs with PyTorch.
#
# Required environment:
#   LIBTORCH_ROOT  path to LibTorch (tested with 2.7.1+cpu, cxx11 ABI)
#   PYTHON         Python interpreter with PyTorch 2.7.1+cpu installed
# Optional environment: ODIN, FUTHARK, CMAKE, CC (see scripts/build.sh)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${ROOT}/build"
PYTHON="${PYTHON:-python3}"
CMAKE="${CMAKE:-cmake}"

if [[ -z "${PYTHON:-}" ]]; then
  echo "error: PYTHON is not set" >&2
  exit 2
fi
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "error: Python interpreter not found: $PYTHON" >&2
  exit 2
fi

"${ROOT}/scripts/build.sh"

echo
echo "== C ABI smoke test =="
"$CMAKE" --build "${BUILD}/cmake" --target odintorch_c_smoke --parallel 2 >/dev/null
"${BUILD}/cmake/odintorch_c_smoke"

echo
echo "== Odin tests =="
"${BUILD}/bin/odintorch_odin_tests" | tee "${BUILD}/odin-test-output.txt"

echo
echo "== PyTorch reference comparison =="
"$PYTHON" "${ROOT}/tests/python/check_reference.py" "${BUILD}/odin-test-output.txt"
