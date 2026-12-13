#!/bin/sh
# Inspect the native link requirements without installing CANN or running device code.
set -eu
cd "$(dirname "$0")/.."

check_native_libraries() {
    expected=$1
    shift
    if ! output=$(cargo rustc --color never --lib --crate-type staticlib "$@" -- --print native-static-libs 2>&1); then
        printf '%s\n' "$output" >&2
        exit 1
    fi
    actual=$(printf '%s\n' "$output" | tr ' ' '\n' | grep -E '^-l(ascendcl|nnopbase|opapi)$' | sort -u | paste -sd ' ' -)
    if [ "$actual" != "$expected" ]; then
        printf 'Unexpected CANN libraries for cargo rustc %s\nExpected %s\n%s\n' "$*" "$expected" "$output" >&2
        exit 1
    fi
}

check_native_libraries '-lascendcl -lnnopbase -lopapi'
check_native_libraries '-lascendcl' --no-default-features
check_native_libraries '-lascendcl' --no-default-features --features kernel
check_native_libraries '-lascendcl -lnnopbase -lopapi' --all-features
