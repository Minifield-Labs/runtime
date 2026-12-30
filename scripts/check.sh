#!/usr/bin/env bash
# Portable checks and explicit hardware release gates.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    printf '%s\n' 'usage: scripts/check.sh quick|ci|gpu|gpu-metal|gpu-cuda|wasm|browser [ARGS...]|qualify PROFILE|bench PROFILE' >&2
    exit 2
}

require() {
    command -v "$1" >/dev/null 2>&1 || { printf 'Required tool is missing: %s\n' "$1" >&2; exit 1; }
}

qualification_tests() {
    require uv
    uv run --locked --project tools/qualification python -m unittest discover -s tools/qualification/tests -v
}

converter_checks() {
    require uv
    (
        cd tools/converters
        uv run --locked pytest
        uv run --locked ruff check .
        uv run --locked ruff format --check .
        uv run --locked python tests/check_rust_compatibility.py --repo-root ../..
    )
}

[[ $# -ge 1 ]] || usage
mode="$1"
shift
require cargo
case "$mode" in
    quick)
        [[ $# -eq 0 ]] || usage
        cargo +1.89.0 fmt --all --check
        cargo +1.89.0 test --locked -p minifield-backend-cpu -p minifield-kernels-simd \
            -p minifield-executor-core -p minifield-json-grammar -p minifield-text-tokenizer
        qualification_tests
        ;;
    ci)
        [[ $# -eq 0 ]] || usage
        require uv
        require node
        require npm
        node --input-type=module -e 'if (Number(process.versions.node.split(".")[0]) < 22) throw Error("Node 22 or newer is required")'
        cargo +1.89.0 fmt --all --check
        cargo +1.89.0 test --workspace --all-targets --locked
        cargo +1.89.0 test --locked -p minifield-json-grammar --features verification --test verified_generation
        cargo +1.89.0 clippy --workspace --all-targets --all-features --locked -- -D warnings
        RUSTDOCFLAGS="-D warnings" cargo +1.89.0 doc --workspace --all-features --no-deps --locked
        uv run --locked --project tools/qualification python scripts/check_contracts.py
        uv run --locked --project tools/qualification python scripts/check_repository.py --self-test
        uv run --locked --project tools/qualification python scripts/check_repository.py
        cargo +1.89.0 test --manifest-path tools/quant-reference/Cargo.toml --locked
        qualification_tests
        uv run --locked --project tools/qualification ruff check tools/qualification
        uv run --locked --project tools/qualification ruff format --check tools/qualification
        npm test
        converter_checks
        ;;
    gpu)
        [[ $# -eq 0 ]] || usage
        MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test -p minifield-backend-wgpu \
            --features experimental-kernels --locked --lib --test lowbits --test parity --test int8 --test encoder \
            -- --test-threads=1
        ;;
    gpu-metal)
        [[ $# -eq 0 ]] || usage
        [[ "$(uname -s)" == "Darwin" ]] || {
            printf '%s\n' 'Native Metal qualification requires macOS.' >&2
            exit 1
        }
        MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test -p minifield-backend-metal \
            --locked --lib --test parity --test packed_tile8 -- --ignored --nocapture --test-threads=1
        ;;
    gpu-cuda)
        [[ $# -eq 0 ]] || usage
        [[ "$(uname -s)" == "Linux" ]] || {
            printf '%s\n' 'Native CUDA qualification requires Linux.' >&2
            exit 1
        }
        require python3
        python3 tools/check_spills.py
        MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test -p minifield-backend-cuda \
            --locked --lib --test parity -- --ignored --nocapture --test-threads=1
        MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test -p minifield-executor-core \
            --locked --lib bad_bf16_tail_retires_before_same_lane_retry \
            -- --ignored --nocapture --test-threads=1
        ;;
    wasm)
        [[ $# -eq 0 ]] || usage
        cargo +1.89.0 check --workspace --target wasm32-unknown-unknown --locked
        printf '%s\n' 'WASM compilation passed. Browser execution requires scripts/check.sh browser.' >&2
        ;;
    browser)
        [[ $# -ge 1 ]] || usage
        require node
        require wasm-bindgen
        node scripts/build_web.mjs
        node scripts/check_browser.mjs "$@"
        ;;
    qualify|bench)
        [[ $# -eq 1 ]] || usage
        require uv
        cargo +1.89.0 build --release --locked -p minifield-web-demo --example classify
        uv run --locked --project tools/qualification python tools/qualification/runner.py "$mode" "$1"
        ;;
    *) usage ;;
esac
