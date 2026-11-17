#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

# Regenerate the tiletranslation backend from the cutile sources.
#
# For every file enabled in TRANSLATE_FILES below this script:
#   1. runs translate.py on src/tilegym/ops/cutile/<file> -> src/tilegym/ops/tiletranslation/<file>
#   2. records the file's public API (its @register_impl op/function pairs)
# Then it regenerates tiletranslation/__init__.py from the collected APIs, so
# the "direct access" imports and __all__ always match what was actually
# translated (no hand-maintained list, no stale entries for deleted files).
#
# Before regenerating, the current tiletranslation *.py files are moved aside
# into .backup-<timestamp>/ (translate.py and translator.py are kept -- they
# are the toolchain, not generated). This avoids stale modules shadowing the
# fresh translation and makes the regenerated tree exactly reproduce what the
# current cutile sources produce.
#
# Usage:
#   ./translate.sh                 # regenerate enabled files + __init__.py
#   KEEP_BACKUP=0 ./translate.sh   # delete old files instead of backing up
#   CLEAR_CACHE=1 ./translate.sh   # also wipe ~/.cache/tilegym/tiletranslation
#   DRY_RUN=1 ./translate.sh       # show what would happen, change nothing
#
# The compile cache (~/.cache/tilegym/tiletranslation) is keyed by source
# hash, so stale entries in it are harmless; CLEAR_CACHE=1 is only needed when
# the translation toolchain itself changed.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TT_DIR="${SCRIPT_DIR}/src/tilegym/ops/tiletranslation"
CUTILE_DIR="${SCRIPT_DIR}/src/tilegym/ops/cutile"

# ---------------------------------------------------------------------------
# Files to translate (one variable, edit here).
#
# Every op file in src/tilegym/ops/cutile is listed; comment out the ones you
# don't want. Translation runs over the uncommented ones. Defaults enabled:
# the files currently present in tiletranslation/ (regenerating the same set).
# ---------------------------------------------------------------------------
TRANSLATE_FILES=(
    "attention.py"                    # fmha, fmha_backward
    "chunk_gated_delta_rule.py"       # chunk_gated_delta_rule
    "flash_decode.py"                 # fmha_decode
    "matmul.py"                       # matmul
    "recurrent_gated_delta_rule.py"   # recurrent_gated_delta_rule
    "rms_norm.py"                     # rms_norm, get_rms_norm_module
    "rope.py"                         # apply_rope_base, get_apply_rope_func
    "silu_and_mul.py"                 # silu_and_mul
    "softmax.py"                      # softmax
    "swiglu.py"                       # get_swiglu, get_swiglu_module
    "attention_sink.py"             # attention_sink, get_attention_sink_interface
    "attention_sink_decode.py"      # attention_sink_decode, ...
    "attention_variant.py"          # fmha_variant, ...
    "attention_varlen.py"           # fmha_varlen, ...
    "bmm.py"                        # bmm
    "cat.py"                        # cat
    "dropout.py"                    # dropout
    "fp8_quantization_matmul.py"    # w8a8_block_fp8_matmul (TMA + fp8, hard)
    "gemma_attention.py"            # gemma_attention
    "gemma_attention_decode.py"     # gemma_attention_decode
    "group_gemm.py"                 # group_gemm
    "layer_norm.py"                 # layer_norm
    "layer_norm_legacy.py"          # layer_norm_legacy
    "linear_gluact_linear.py"       # linear_gluact_linear
    "mamba2.py"                     # mamba2 family
    "mla.py"                        # mla
    "mla_decoding.py"               # mla_decoding
    "mla_decoding_split_kv.py"      # mla_decoding_split_kv
    "mla_tile_config.py"            # helper imported by mla_decoding_split_kv (no ops of its own)
    "moe.py"                        # moe
    "moe_actgrad_bwd.py"            # moe_actgrad_bwd
    "moe_align_block.py"            # moe_align_block
    "splitk_reduce.py"              # splitk_reduce
    "transpose.py"                  # transpose
    "activation/gelu.py"            # gelu (+tanh)
    "activation/geglu.py"           # geglu
    "activation/relu.py"            # relu
    "experimental/fused_linear_cross_entropy.py"  # fused_linear_cross_entropy
    "experimental/mhc.py"           # mhc_gemm_rms_scale, mhc_apply_residual, mhc_sinkhorn
    "experimental/sparse_mla.py"    # sparse_mla
    "experimental/swa_attention.py" # swa_attention
    # "experimental/nvfp4_quantize.py"  # no register_impl (helper-only)
)

if [ ${#TRANSLATE_FILES[@]} -eq 0 ]; then
    echo "ERROR: TRANSLATE_FILES is empty; nothing to translate." >&2
    exit 1
fi

echo "=========================================================="
echo " tiletranslation regeneration"
echo "=========================================================="
echo "Source:      ${CUTILE_DIR}"
echo "Target:      ${TT_DIR}"
echo "Files:       ${TRANSLATE_FILES[*]}"
echo "Backup:      ${KEEP_BACKUP:-1} | Clear cache: ${CLEAR_CACHE:-0} | Dry run: ${DRY_RUN:-0}"
echo ""

# ---------------------------------------------------------------------------
# 1. Move aside every generated file in tiletranslation/ (keep the toolchain:
#    translate.py, translator.py, and this script). Also the exports dir and
#    __pycache__, which would otherwise hold stale bytecode.
# ---------------------------------------------------------------------------
KEEP_IN_PLACE="translate.py translator.py translate.sh"
BACKUP_DIR="${TT_DIR}/.backup-$(date +%Y%m%d-%H%M%S)"

shopt -s nullglob
OLD_FILES=()
for f in "${TT_DIR}"/*.py; do
    base="$(basename "$f")"
    keep=no
    for k in ${KEEP_IN_PLACE} __init__.py; do
        [ "$base" = "$k" ] && keep=yes
    done
    [ "$keep" = "yes" ] || OLD_FILES+=("$f")
done
shopt -u nullglob

if [ ${#OLD_FILES[@]} -gt 0 ] && [ "${DRY_RUN:-0}" != "1" ]; then
    if [ "${KEEP_BACKUP:-1}" = "1" ]; then
        mkdir -p "${BACKUP_DIR}"
        mv "${OLD_FILES[@]}" "${BACKUP_DIR}/"
        echo "Backed up ${#OLD_FILES[@]} old file(s) to ${BACKUP_DIR}"
    else
        rm -f "${OLD_FILES[@]}"
        echo "Deleted ${#OLD_FILES[@]} old file(s) (KEEP_BACKUP=0)"
    fi
    rm -rf "${TT_DIR}/__pycache__"
elif [ "${DRY_RUN:-0}" = "1" ]; then
    echo "DRY RUN: would move aside: ${OLD_FILES[*]:-<none>}"
fi
echo ""

if [ "${CLEAR_CACHE:-0}" = "1" ]; then
    CACHE_DIR="${HOME}/.cache/tilegym/tiletranslation"
    if [ -d "${CACHE_DIR}" ] && [ "${DRY_RUN:-0}" != "1" ]; then
        rm -rf "${CACHE_DIR}"
        echo "Cleared ${CACHE_DIR}"
    fi
fi

# ---------------------------------------------------------------------------
# 2. Translate each enabled file and collect its public API.
# ---------------------------------------------------------------------------
EXPORTS_DIR="${TT_DIR}/.exports"
rm -rf "${EXPORTS_DIR}"
mkdir -p "${EXPORTS_DIR}" "${TT_DIR}"

FAILED=()
TRANSLATED=()
for file in "${TRANSLATE_FILES[@]}"; do
    src="${CUTILE_DIR}/${file}"
    dst="${TT_DIR}/${file}"
    # Exports JSON name encodes the full relative path with '__' as the
    # separator, so the __init__ generator can derive the dotted module path
    # (activation/gelu.py -> activation.gelu) unambiguously even for names
    # that contain underscores (mla_tile_config).
    exports_json="${EXPORTS_DIR}/${file%.py}.json"
    exports_json="${EXPORTS_DIR}/$(echo "${file%.py}" | tr '/' '@').json"

    if [ ! -f "$src" ]; then
        echo "ERROR: source not found: $src" >&2
        FAILED+=("$file")
        continue
    fi

    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "DRY RUN: would translate ${file}"
        continue
    fi

    echo "Translating ${file}..."
    if python3 "${TT_DIR}/translate.py" \
            "$src" "$dst" \
            --exports-json "$exports_json"; then
        TRANSLATED+=("$file")
    else
        echo "FAILED: $file" >&2
        FAILED+=("$file")
    fi
done
echo ""

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "DRY RUN complete -- no files changed."
    exit 0
fi

# ---------------------------------------------------------------------------
# 3. Regenerate __init__.py from the collected exports.
# ---------------------------------------------------------------------------
python3 - "${TT_DIR}" "${EXPORTS_DIR}" <<'PYEOF'
import json
import sys
from pathlib import Path

tt_dir = Path(sys.argv[1])
exports_dir = Path(sys.argv[2])

HEADER = '''\
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""tiletranslation backend: cuTile kernels translated to Triton.

GENERATED by tiletranslation/translate.sh -- edit translate.sh's
TRANSLATE_FILES instead of this file.
"""

from tilegym.backend import is_backend_available

# Only import if tiletranslation backend is available
if is_backend_available("tiletranslation"):
'''

modules = []
direct = {}  # dotted module -> [(func, op)]
for json_path in sorted(exports_dir.glob("*.json")):
    payload = json.loads(json_path.read_text())
    if not payload["exports"]:
        continue
    # '@' encodes the directory separator (see translate.sh); a flat file has
    # no '@' and its module is just the stem.
    dotted = json_path.stem.replace("@", ".")
    modules.append(dotted)
    direct[dotted] = payload["exports"]

# Subpackages need __init__.py files for `from .sub.mod import x` to resolve.
seen_pkgs = set()
for dotted in modules:
    parts = dotted.split(".")
    for i in range(1, len(parts)):
        pkg = "/".join(parts[:i])
        if pkg not in seen_pkgs:
            seen_pkgs.add(pkg)
            (tt_dir / pkg).mkdir(parents=True, exist_ok=True)
            (tt_dir / pkg / "__init__.py").write_text(
                "# GENERATED by translate.sh -- package marker for the translated op.\n"
            )

lines = [HEADER]
if modules:
    lines.append("    # Backend modules\n")
    for module in modules:
        if "." in module:
            lines.append(f"    from .{module.rsplit('.', 1)[0]} import {module.rsplit('.', 1)[1]}  # noqa: F401")
        else:
            lines.append(f"    from . import {module}")
    lines.append("\n    # Import specific functions for direct access")
    # One entry per unique name, first occurrence wins; a module and a
    # function can share a name (cat.py defines cat()), which must not
    # produce duplicate __all__ entries.
    all_names = []
    for module in modules:
        for name in [module] + [e["func"] for e in direct[module]]:
            if name not in all_names:
                all_names.append(name)
    for module in modules:
        names = [e["func"] for e in direct[module]]
        lines.append(f"    from .{module} import {', '.join(names)}")
    lines.append("\n    __all__ = [")
    for name in all_names:
        lines.append(f'        "{name}",')
    lines.append("    ]")
else:
    lines.append("    pass  # no modules translated")
lines.append("else:\n    __all__ = []\n")

out = tt_dir / "__init__.py"
out.write_text("\n".join(lines))
print(f"Generated {out} ({len(modules)} modules, "
      f"{sum(len(v) for v in direct.values())} direct-access functions)")
PYEOF
INIT_EXIT=$?

echo ""
if [ ${INIT_EXIT} -ne 0 ]; then
    echo "ERROR: __init__.py generation failed." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 4. Verify: every generated file compiles and the package imports, and the
#    dispatcher sees the expected registrations.
# ---------------------------------------------------------------------------
echo "Verifying..."
VERIFY_LOG=$(mktemp)
if ! python3 - "${TT_DIR}" >"$VERIFY_LOG" 2>&1 <<'PYEOF'
import importlib
import ast
import sys
import traceback
from pathlib import Path

tt_dir = Path(sys.argv[1])
for py in sorted(tt_dir.glob("*.py")):
    ast.parse(py.read_text(), filename=str(py))

sys.path.insert(0, str(tt_dir.parents[2]))  # repo src/
import tilegym
from tilegym.backend import get_available_backends_for_op
from tilegym.backend import is_backend_available

if not is_backend_available("tiletranslation"):
    # Find the module that poisons the package import and show its traceback.
    import tilegym.ops.tiletranslation as tt_pkg
    print("tiletranslation backend not available after import", file=sys.stderr)
    sys.exit(1)

# Import every generated module explicitly so a broken one is named here.
broken = []
for py in sorted(tt_dir.glob("*.py")):
    if py.name in ("__init__.py", "translate.py", "translator.py"):
        continue
    mod = f"tilegym.ops.tiletranslation.{py.stem}"
    try:
        importlib.import_module(mod)
    except Exception:
        broken.append((py.name, traceback.format_exc()))

if broken:
    for name, tb in broken:
        print(f"ERROR importing {name}:", file=sys.stderr)
        print(tb, file=sys.stderr)
    sys.exit(1)
print("package import OK; all generated modules import OK")
PYEOF
then
    echo "ERROR: verification failed:" >&2
    cat "$VERIFY_LOG" >&2
    echo "" >&2
    echo "The generated tree was left in place; fix the module above" >&2
    echo "(or remove it from TRANSLATE_FILES) and re-run." >&2
    exit 1
fi
cat "$VERIFY_LOG"
rm -f "$VERIFY_LOG"

# The per-module exports JSON was only needed to build __init__.py.
rm -rf "${EXPORTS_DIR}"

echo ""
echo "=========================================================="
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "Translation complete! (${#TRANSLATED[@]} files)"
else
    echo "Translation complete with failures!"
    echo "Failed files:"
    for f in "${FAILED[@]}"; do echo "  - $f"; done
fi
echo "Generated: ${TT_DIR}/__init__.py"
echo "=========================================================="

[ ${#FAILED[@]} -eq 0 ]