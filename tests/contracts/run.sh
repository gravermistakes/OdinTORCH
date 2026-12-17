#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=tests/contracts
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
mode=${1:-all}
case "$mode" in all|oracle|green|red|odin|native) ;; *) echo "usage: $0 [all|oracle|green|red|odin|native]" >&2; exit 2;; esac
cc=${CC:-cc}
flags=(-std=c11 -Wall -Wextra -Werror -Ibridge/include)
passed=0 failed=0 errors=0
run() {
    local name=$1 status=0
    shift
    timeout "${CASE_TIMEOUT:-60s}" "$@" >"$out/log" 2>&1 || status=$?
    case $status in
        0) echo "PASS $name"; passed=$((passed+1)); return ;;
        1) echo "FAIL $name"; failed=$((failed+1)) ;;
        *) echo "ERROR $name (status $status)"; errors=$((errors+1)) ;;
    esac
    cat "$out/log"
}
if [[ $mode == all || $mode == oracle || $mode == red ]]; then
    "$cc" "${flags[@]}" -ffunction-sections -Wl,--gc-sections "$src/oracle.c" -lm -o "$out/oracle" || exit 2
    run smoke_comparator "$out/oracle"
fi
if [[ $mode != oracle ]]; then
    root=$PWD/build/lib
    if [[ ! -f $root/libodintorch.so ]]; then
        echo 'Missing bridge. Build with scripts/build.sh first.' >&2
        exit 2
    fi
    export LD_LIBRARY_PATH="$root${LIBTORCH_ROOT:+:$LIBTORCH_ROOT/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ $mode != odin ]]; then
        "$cc" "${flags[@]}" "$src/native.c" -L"$root" -lodintorch -pthread -lm -o "$out/native" || exit 2
        green=(boundaries good_seed broadcast strided empty view_lifetime isolation finite_difference)
        red=(nan_case pos_inf neg_inf upper lower bad_seed nonleaf higher_order)
        cases=()
        if [[ $mode != red ]]; then cases+=("${green[@]}"); fi
        if [[ $mode != green ]]; then cases+=("${red[@]}"); fi
        for name in "${cases[@]}"; do run "$name" "$out/native" "$name"; done
    fi
    if [[ $mode == all || $mode == green || $mode == odin ]]; then
        "${ODIN:-odin}" build "$src/odin" -collection:odintorch="$PWD" -out:"$out/odin" \
            -extra-linker-flags:"-L$root -Wl,-rpath,$root" || exit 2
        run odin_controls "$out/odin"
    fi
fi
echo "$passed passed, $failed failed, $errors errors"
if (( errors )); then exit 2; fi
if (( failed )); then exit 1; fi
