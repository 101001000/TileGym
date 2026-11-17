#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

# Run the validation (correctness) tests for tests/ops and produce a
# comprehensive pass/fail summary.
#
# Only validation tests are run. Every benchmarking test in tests/ops lives in
# functions named test_perf* (test_perf, test_perf_llm, test_perf_variants,
# test_perf_varlen) -- verified by scanning the sources: no other test
# function calls a benchmarking helper. This script therefore deselects them
# with -k "not perf".
#
# Usage:
#   ./run_validation.sh [OUTPUT_DIR]
#
# Environment:
#   PYTHON_BIN   Python interpreter to use.
#                Default: venv_tilegym/bin/python if present, else python3.
#   PYTEST_ARGS  Extra pytest arguments, shell-parsed (quotes are honored).
#                Example: PYTEST_ARGS='-k "rope and droptokens"' ./run_validation.sh
#   OUTPUT_DIR   Where logs, the junit XML, and the summary are written.
#                Default: <repo root>/validation_results
#
# Outputs:
#   validation_output.txt   Full pytest output (raw log)
#   validation_junit.xml    Per-test machine-readable results
#   validation_summary.txt  The pass/fail list printed at the end

set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${SCRIPT_DIR}"
OUTPUT_DIR="${1:-${ROOT}/validation_results}"
mkdir -p "${OUTPUT_DIR}"

if [ -n "${PYTHON_BIN}" ]; then
    PY="${PYTHON_BIN}"
elif [ -x "${ROOT}/venv_tilegym/bin/python" ]; then
    PY="${ROOT}/venv_tilegym/bin/python"
else
    PY="python3"
fi

# Use the repo's source tree, mirroring benchmark_hf_model.sh, so the current
# kernels are tested even when an older tilegym is pip-installed.
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

# The validation run must exercise the tiletranslation backend (the user's
# "cutile" path: cuTile kernels translated to Triton and run through torch).
# Non-parametrized tests follow the default backend, which
# _load_from_environment may silently fall back from; parametrized tests only
# include tiletranslation params when the backend is available at collection
# time. Pin the default explicitly and refuse to run if tiletranslation is
# not usable.
export CUTILE_TUTORIALS_BACKEND=tiletranslation

# Make silent fallbacks impossible: without this, an op with no
# tiletranslation implementation silently runs another backend's (or the
# torch default) implementation and the test passes without validating
# tiletranslation at all. With it, the dispatch raises NotImplementedError
# and the test shows up FAILED, exposing the real coverage gap.
export DISABLE_FALLBACK="${DISABLE_FALLBACK:-1}"

echo "Backend preflight:"
"${PY}" - <<'PYEOF'
import importlib.util
import shutil
import sys

import tilegym
from tilegym.backend import get_current_backend
from tilegym.backend import is_backend_available
from tilegym.backend.selector import _TILETRANSLATION_TOOLS

print(f"  default backend: {get_current_backend()}")

missing = []
if importlib.util.find_spec("cuda.tile") is None:
    missing.append("cuda.tile (pip install cuda-tile)")
if importlib.util.find_spec("triton") is None:
    missing.append("triton")
for tool in _TILETRANSLATION_TOOLS:
    if shutil.which(tool) is None:
        missing.append(f"{tool} on PATH (Triton-to-tile-IR build)")
for backend in ("tiletranslation", "cutile", "droptokens", "tilecpp", "triton", "cutile-rs"):
    status = "available" if is_backend_available(backend) else "UNAVAILABLE"
    print(f"  {backend:<16} {status}")

if missing:
    print("ERROR: tiletranslation backend is not usable, missing:", file=sys.stderr)
    for item in missing:
        print(f"       - {item}", file=sys.stderr)
    sys.exit(1)
if not is_backend_available("tiletranslation"):
    print("ERROR: tiletranslation backend is not available (see above).", file=sys.stderr)
    sys.exit(1)
print("  tiletranslation backend is mandatory for this run: OK")
PYEOF
if [ $? -ne 0 ]; then
    exit 1
fi
echo ""

# By default only tiletranslation runs are validated: drop the other backends'
# parametrizations. Non-parametrized tests (and tests without a backend param)
# run on the pinned default backend (tiletranslation). Overriding behavior:
# set VALIDATE_ALL_BACKENDS=1 to run every available backend.
KEXPR="not perf and not cutile and not triton and not tilecpp and not droptokens and not cutile-rs and not pytorch"
if [ "${VALIDATE_ALL_BACKENDS:-0}" = "1" ]; then
    KEXPR="not perf"
fi

# ---------------------------------------------------------------------------
# Test files to validate (one variable, edit here).
#
# Full list of validation test files under tests/ops; comment out the ones you
# don't want. Currently enabled: the three ops with tiletranslation coverage
# (matmul, rms_norm, rope).
#
# NOTE on scope: file paths are relative to tests/ops. Adding a file here does
# not guarantee it validates tiletranslation -- a test only validates your
# backend when its backend parametrization includes "tiletranslation" (or it
# is non-parametrized and goes through the dispatcher). Files like
# test_causal_conv1d_lfm2.py call kernels directly and ignore the backend.
# ---------------------------------------------------------------------------
TEST_FILES=(
    "test_matmul.py"                          # matmul + W8A8 block FP8 (FP8 = cutile only)
    "test_rms_norm.py"                        # rms norm fwd/bwd
    "test_rope.py"                            # rope fwd/bwd, full + partial
    "test_attention.py"                     # fmha baseline correctness (sm-skipped)
    "test_attention_sink.py"                # attention with sinks (tiletranslation NOT registered)
    "test_attention_variant.py"             # fmha variant matrix (large)
    "test_attention_varlen.py"              # varlen fmha
    "test_bmm.py"                           # batched matmul
    "test_cat.py"                           # cat
    "test_causal_conv1d_lfm2.py"            # calls lfm2 cuTile kernels directly (backend-independent)
    "test_chunk_gated_delta_rule.py"        # gated delta rule chunked
    "test_dropout.py"                       # dropout (statistical checks)
    "test_dropout_backward.py"              # dropout backward
    "test_flash_decode.py"                  # decode attention
    "test_gemma_attention.py"               # gemma3 attention
    "test_gemma_attention_decode.py"        # gemma3 decode attention
    "test_group_gemm.py"                    # grouped gemm
    "test_layer_norm.py"                    # layer norm
    "test_layer_norm_legacy.py"             # legacy layer norm
    "test_linear_gluact_linear.py"          # fused linear-gluact-linear
    "test_mamba2.py"                        # mamba2 (needs einops)
    "test_mla.py"                           # multi-head latent attention
    "test_mla_decoding.py"                  # mla decoding
    "test_mla_decoding_split_kv.py"         # mla decoding split-kv
    "test_moe.py"                           # moe
    "test_moe_actgrad_bwd.py"               # moe act/grad backward
    "test_recurrent_gated_delta_rule.py"    # gated delta rule recurrent
    "test_silu_and_mul.py"                  # silu * x
    "test_softmax.py"                       # softmax (+tma/chunked/multi-wave)
    "test_splitk_reduce.py"                 # split-k reduce
    "test_swiglu.py"                        # swiglu fwd/bwd
    "test_transpose.py"                     # transpose
    "activation/test_gelu.py"               # gelu (+tanh)
    "activation/test_geglu.py"              # geglu
    "activation/test_relu.py"               # relu
    "experimental/test_attention_backward.py"
    "experimental/test_fused_linear_cross_entropy.py"
    "experimental/test_fused_swiglu_backward.py"
    "experimental/test_mhc.py"
    "experimental/test_nvfp4_quantize.py"   # nvfp4 quantize (shapes/dtypes/invalid)
    "experimental/test_rmsnorm_backward.py"
    "experimental/test_sparse_mla.py"
    "experimental/test_swa_attention.py"    # sliding-window attention
)

# -k can select files by substring of the test id (the file name is part of the
# node id), so join the basenames with "or". Substring matching means
# "test_mla.py" would also match "test_mla_decoding.py"; avoid by keeping such
# prefixes mutually exclusive (they are, except mla/mla_decoding -- those are
# distinguished by their ".py" suffix, so use explicit basename matches here).
join_expr() {
    local out=""
    local f
    for f in "${TEST_FILES[@]}"; do
        local base="${f##*/}"
        if [ -z "$out" ]; then out="$base"; else out="$out or $base"; fi
    done
    printf '%s' "$out"
}
TEST_FILES_EXPR="$(join_expr)"

# Compose the final -k here is deferred until after PYTEST_ARGS parsing below
# (a user-supplied -k must be AND-combined, not silently overridden).
OUTPUT_LOG="${OUTPUT_DIR}/validation_output.txt"
JUNIT_XML="${OUTPUT_DIR}/validation_junit.xml"
SUMMARY="${OUTPUT_DIR}/validation_summary.txt"

echo "=========================================================="
echo " tests/ops validation run"
echo "=========================================================="
echo "Python:      ${PY}"
echo "Output dir:  ${OUTPUT_DIR}"
echo "Extra args:  ${PYTEST_ARGS:-<none>}"
echo "Test files:  ${TEST_FILES_EXPR}"
echo "Backend filter: ${KEXPR}"
echo ""

# shellcheck disable=SC2086  # PYTEST_ARGS is intentionally shell-parsed so quoted -k expressions work
eval "set -- ${PYTEST_ARGS:-}"

# If PYTEST_ARGS carries its own -k, combine it with (not replace) the file +
# backend selection: pytest's last -k would otherwise win silently.
USER_KEXPR=""
ARGS=()
while [ "$#" -gt 0 ]; do
    if [ "$1" = "-k" ] || [ "$1" = "--keyword" ]; then
        USER_KEXPR="$2"
        shift 2
    else
        ARGS+=("$1")
        shift
    fi
done
set -- "${ARGS[@]}"
if [ -n "${USER_KEXPR}" ]; then
    KEXPR="(${USER_KEXPR}) and ${KEXPR}"
    echo "NOTE: combining PYTEST_ARGS -k with the default backend filter."
fi

KEXPR_FINAL="(${TEST_FILES_EXPR}) and ${KEXPR}"

# Show which test files are being run and how many validation tests each has,
# so the scope of the run is clear before it starts. Uses the same filter as
# the actual run below.
echo "Test files to run (per file, after file+backend filtering):"
"${PY}" -m pytest \
    "${ROOT}/tests/ops" \
    --collect-only -q \
    ${KEXPR_FINAL:+-k "$KEXPR_FINAL"} \
    "$@" \
    2>/dev/null | awk -F'::' '/::/{print $1}' | sort | uniq -c | awk '{printf "  %4d  %s\n", $1, $2}'
echo ""

# -v prints one live line per test as it finishes ("... PASSED/FAILED [ n%]"),
# so progress including each test's status streams to the console and the log
# while the run is going. The end-of-run pass/fail list still comes from the
# junit XML below.
"${PY}" -m pytest \
    "${ROOT}/tests/ops" \
    -v \
    -ra \
    --tb=short \
    --durations=15 \
    --junitxml="${JUNIT_XML}" \
    ${KEXPR_FINAL:+-k "$KEXPR_FINAL"} \
    "$@" \
    2>&1 | tee "${OUTPUT_LOG}"
PYTEST_EXIT="${PIPESTATUS[0]}"

echo ""
echo "Generating summary..."

if [ ! -f "${JUNIT_XML}" ]; then
    # Collection-level failure (import/syntax error): pytest exits before
    # writing the junit XML, so surface the tail of the raw log instead.
    echo "No junit XML produced -- pytest failed before running any test." | tee "${SUMMARY}"
    tail -40 "${OUTPUT_LOG}" | tee -a "${SUMMARY}"
    exit "${PYTEST_EXIT}"
fi

"${PY}" - "${JUNIT_XML}" >"${SUMMARY}" <<'PYEOF'
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

junit = Path(sys.argv[1])
tree = ET.parse(junit)
root = tree.getroot()
suites = root.iter("testsuite") if root.tag == "testsuites" else [root]

results = []  # (status, file, test_id, duration_s, message)
totals = {}
for suite in suites:
    for case in suite.iter("testcase"):
        classname = case.get("classname", "")
        name = case.get("name", "?")
        # Collection-level entries (import/syntax skips) put the module in
        # `name` with an empty `classname`.
        source = classname or name
        module = next((p for p in source.split(".") if p.endswith(".py")), None)
        if module:
            file = f"tests/ops/{module}"
            test_id = name if classname else f"{file} (collection)"
        else:
            module = next((p for p in source.split(".") if p.startswith("test_")), source)
            file = f"tests/ops/{module}.py"
            test_id = f"{file}::{name}"
        duration = float(case.get("time", 0.0) or 0.0)

        failure = case.find("failure")
        error = case.find("error")
        skipped = case.find("skipped")
        if error is not None:
            status, message = "ERROR", (error.get("message") or error.text or "").strip()
        elif failure is not None:
            status, message = "FAILED", (failure.get("message") or failure.text or "").strip()
        elif skipped is not None:
            status, message = "SKIPPED", (skipped.get("message") or "").strip()
        else:
            status, message = "PASSED", ""
        totals[status] = totals.get(status, 0) + 1
        results.append((status, file, test_id, duration, message))

width = max(len(r[2]) for r in results) if results else 60


def fmt(status, test_id, duration, message):
    return f"{status:<7} {test_id:<{width}}  {duration:>8.2f}s  {message[:140]}"


problem_statuses = ["ERROR", "FAILED"]
print("=" * (width + 60))
print(" VALIDATION SUMMARY -- tests/ops (tiletranslation backend, benchmarks excluded)")
print("=" * (width + 60))

for status in problem_statuses:
    entries = [r for r in results if r[0] == status]
    if not entries:
        continue
    print(f"\n{status} ({len(entries)}):")
    for _, _, test_id, duration, message in entries:
        print(fmt(status, test_id, duration, message))

skipped = [r for r in results if r[0] == "SKIPPED"]
if skipped:
    print(f"\nSKIPPED ({len(skipped)}):")
    for _, _, test_id, duration, message in skipped:
        print(fmt("SKIPPED", test_id, duration, message))

passed = [r for r in results if r[0] == "PASSED"]
print(f"\nPASSED ({len(passed)}):")
for _, _, test_id, duration, _ in passed:
    print(fmt("PASSED", test_id, duration, ""))

print("\n" + "=" * (width + 60))
total = sum(totals.values())
print(
    f" TOTAL: {total} tests | "
    f"PASSED {totals.get('PASSED', 0)} | "
    f"FAILED {totals.get('FAILED', 0)} | "
    f"ERROR {totals.get('ERROR', 0)} | "
    f"SKIPPED {totals.get('SKIPPED', 0)}"
)
print("=" * (width + 60))
PYEOF

cat "${SUMMARY}"
echo ""
echo "Summary:  ${SUMMARY}"
echo "Full log: ${OUTPUT_LOG}"
echo "JUnit:    ${JUNIT_XML}"

# Sanity check: the run is supposed to exercise tiletranslation. Parametrized
# test ids carry the backend name, so a filter that accidentally excludes
# every tiletranslation test is visible here.
if ! grep -q "tiletranslation" "${JUNIT_XML}"; then
    echo "" >&2
    echo "WARNING: no tiletranslation-parametrized tests appear in the results." >&2
    echo "         Check your PYTEST_ARGS filter; tiletranslation coverage is mandatory for this run." >&2
fi

exit "${PYTEST_EXIT}"
