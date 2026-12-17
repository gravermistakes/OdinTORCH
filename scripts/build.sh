#!/usr/bin/env bash
# Build the C++ bridge, the Futhark kernel library, and the Odin test binary.
#
# Required environment:
#   LIBTORCH_ROOT  path to LibTorch (tested with 2.7.1+cpu, cxx11 ABI)
# Optional environment:
#   ODIN             path to the Odin compiler (default: odin)
#   FUTHARK          path to the Futhark compiler (default: futhark)
#   FUTHARK_BACKEND  Futhark CPU backend: c or multicore (default: c)
#   CMAKE            path to CMake (default: cmake)
#   CC               C compiler for the Futhark-generated C (default: cc)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${ROOT}/build"
ODIN="${ODIN:-odin}"
FUTHARK="${FUTHARK:-futhark}"
FUTHARK_BACKEND="${FUTHARK_BACKEND:-c}"
CMAKE="${CMAKE:-cmake}"
CC="${CC:-cc}"

if [[ -z "${LIBTORCH_ROOT:-}" ]]; then
  echo "error: LIBTORCH_ROOT is not set" >&2
  echo "example: LIBTORCH_ROOT=/opt/libtorch ./scripts/build.sh" >&2
  exit 2
fi
for command in "$ODIN" "$FUTHARK" "$CMAKE" "$CC"; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "error: required command not found: $command" >&2
    exit 2
  fi
done

mkdir -p "${BUILD}/lib" "${BUILD}/generated" "${BUILD}/bin"

echo "[1/5] Configuring and building the LibTorch C++ bridge"
"$CMAKE" -S "$ROOT" -B "${BUILD}/cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${LIBTORCH_ROOT}"
"$CMAKE" --build "${BUILD}/cmake" --parallel 2
cp "${BUILD}/cmake/libodintorch.so" "${BUILD}/lib/libodintorch.so"

case "$FUTHARK_BACKEND" in
  c)
    FUTHARK_LINK_LIBS=(-lm)
    ;;
  multicore)
    FUTHARK_LINK_LIBS=(-lm -lpthread)
    ;;
  *)
    echo "error: unsupported FUTHARK_BACKEND '$FUTHARK_BACKEND' (expected 'c' or 'multicore')" >&2
    exit 2
    ;;
esac

echo "[2/5] Generating and compiling the Futhark kernel library (backend: ${FUTHARK_BACKEND})"
"$FUTHARK" "$FUTHARK_BACKEND" --library \
  -o "${BUILD}/generated/odintorch_kernels" \
  "${ROOT}/kernels/vector_ops.fut"
"$CC" -O2 -fPIC -shared \
  "${BUILD}/generated/odintorch_kernels.c" \
  -o "${BUILD}/lib/libodintorch_kernels.so" \
  "${FUTHARK_LINK_LIBS[@]}"

LINK_FLAGS="-L${BUILD}/lib -Wl,-rpath,${BUILD}/lib -Wl,-rpath,${LIBTORCH_ROOT}/lib"

echo "[3/5] Building the independently spawned Futhark containment worker"
"$ODIN" build "${ROOT}/futhark/worker" \
  -collection:odintorch="${ROOT}" \
  -out:"${BUILD}/bin/odintorch_futhark_worker" \
  -extra-linker-flags:"${LINK_FLAGS}"

echo "[4/5] Building the Odin test binary"
"$ODIN" build "${ROOT}/tests/odin" \
  -collection:odintorch="${ROOT}" \
  -out:"${BUILD}/bin/odintorch_odin_tests" \
  -extra-linker-flags:"${LINK_FLAGS}"

echo "[5/5] Build complete"
echo "  bridge: ${BUILD}/lib/libodintorch.so"
echo "  futhark kernels: ${BUILD}/lib/libodintorch_kernels.so"
echo "  futhark worker: ${BUILD}/bin/odintorch_futhark_worker"
echo "  odin test binary: ${BUILD}/bin/odintorch_odin_tests"
echo "  next: ./scripts/test.sh"
