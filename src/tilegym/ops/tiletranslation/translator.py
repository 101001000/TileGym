import hashlib
import inspect
import math
import os
import subprocess
from pathlib import Path
from contextlib import nullcontext

import torch
import triton
import triton.testing
from types import SimpleNamespace

import cuda.tile as ct
from cuda.tile.compilation import CallingConvention, KernelSignature, export_kernel
from cuda.tile.compilation._signature import ArrayConstraint, ConstantConstraint, ScalarConstraint
from cuda.tile.compilation._signature import ListConstraint
from cuda.tile._annotated_function import HomogeneousTupleNode, HeterogeneousTupleNode

from tilegym.ops.cache_utils import get_cache_dir

DEFAULT_SM_ARCH = "sm_120"
_pending_events = []

# torch.dtype -> cuda.tile DType (covers the dtypes TileGym kernels use)
_TORCH_TO_CT_DTYPE = {
    torch.bool: ct.bool_,
    torch.int8: ct.int8,
    torch.int16: ct.int16,
    torch.int32: ct.int32,
    torch.int64: ct.int64,
    torch.uint8: ct.uint8,
    torch.uint16: ct.uint16,
    torch.uint32: ct.uint32,
    torch.uint64: ct.uint64,
    torch.float16: ct.float16,
    torch.bfloat16: ct.bfloat16,
    torch.float32: ct.float32,
    torch.float64: ct.float64,
    torch.float8_e4m3fn: ct.float8_e4m3fn,
    torch.float8_e5m2: ct.float8_e5m2,
}

_INT32_MAX = 2**31 - 1


def get_l2_cache_size(device: torch.device) -> int | None:
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).L2_cache_size
    if device.type == "xpu":
        return torch.xpu.get_device_properties(device).last_level_cache_size
    return None

def get_sm_arch() -> str:
    """Target GPU architecture for the translation pipeline.

    Read from the ``TILEGYM_SM_ARCH`` environment variable (e.g. ``sm_120``),
    defaulting to ``sm_120``. Kept out of the per-op prepare paths so the
    target is a pipeline-level decision rather than derived from the current
    device at each call site.
    """
    return os.environ.get("TILEGYM_SM_ARCH", DEFAULT_SM_ARCH)

def get_device_capability(device=None) -> tuple[int, int]:
    sm_arch = get_sm_arch()
    capability = int(sm_arch.removeprefix("sm_"))
    return capability // 10, capability % 10

def _array_constraint_from_tensor(t: torch.Tensor) -> ArrayConstraint:
    """Build an ArrayConstraint from tensor metadata alone (no CUDA driver).

    Mirrors what ``KernelSignature.from_kernel_args`` derives from example
    arguments, using only dtype/shape/strides:

    - ``stride_constant[i] = 1`` for unit strides (exact, safe).
    - ``stride_lower_bound_incl[i] = 0`` for strides > 1.
    - ``stride_divisible_by[i] = gcd(stride[i], 16 / itemsize)`` (the same
      16-byte cap the CUDA-path constraint derivation uses).
    - ``base_addr_divisible_by = 16`` bytes: torch allocations are >= 256B
      aligned on every backend, matching the CUDA-path derivation. Floor of 2
      because ``convert-cuda-tile-to-triton`` asserts on a base alignment of 1.
      Override with ``TILEGYM_BASE_ADDR_ALIGN`` if an op must accept
      sub-16B-aligned bases.
    - ``may_alias_internally`` when a zero stride is present.
    - ``index_dtype`` is int32 unless a shape/stride exceeds int32 range.

    ``shape_divisible_by`` stays at 1 (no verifiable assumption).
    """
    try:
        dtype = _TORCH_TO_CT_DTYPE[t.dtype]
    except KeyError as e:
        raise TypeError(f"Unsupported torch dtype for signature generation: {t.dtype}") from e

    shape = t.shape
    strides = t.stride()
    index_dtype = ct.int32 if all(v <= _INT32_MAX for v in (*shape, *strides)) else ct.int64

    byte_cap = max(1, 16 // (dtype.bitwidth // 8))
    stride_div = tuple(math.gcd(s, byte_cap) for s in strides)
    base_addr_align = max(2, int(os.environ.get("TILEGYM_BASE_ADDR_ALIGN", 16)))

    return ArrayConstraint(
        dtype,
        t.dim(),
        index_dtype=index_dtype,
        stride_lower_bound_incl=tuple(0 if s > 1 else None for s in strides),
        alias_groups=(),
        may_alias_internally=any(s == 0 for s in strides),
        stride_constant=tuple(s if s == 1 else None for s in strides),
        stride_divisible_by=stride_div,
        base_addr_divisible_by=base_addr_align,
    )


def _scalar_constraint_from_value(value) -> ScalarConstraint:
    """Build a ScalarConstraint for a plain (non-Constant) scalar argument."""
    if isinstance(value, bool):
        return ScalarConstraint(ct.bool_)
    if isinstance(value, int):
        return ScalarConstraint(ct.int32 if -_INT32_MAX - 1 <= value <= _INT32_MAX else ct.int64)
    if isinstance(value, float):
        return ScalarConstraint(ct.float32)
    raise TypeError(f"Cannot derive a scalar constraint from value {value!r}")


def signature_from_args(kernel, kernel_args, calling_convention: CallingConvention) -> KernelSignature:
    """Driver-free equivalent of ``KernelSignature.from_kernel_args``.

    Builds the signature the kernel would be compiled with for the given
    arguments, without importing a CUDA context (works on machines with
    Intel/AMD GPUs or no GPU at all). Tensors become ``ArrayConstraint`` from
    metadata only; ``ct.Constant``-annotated args become
    ``ConstantConstraint``; plain scalars become ``ScalarConstraint``.
    """
    annotations = kernel._annotated_function.parameter_annotations
    if len(annotations) != len(kernel_args):
        raise ValueError(
            f"Kernel takes {len(annotations)} parameters, got {len(kernel_args)} arguments"
        )

    parameters = []
    for ann, arg in zip(annotations, kernel_args):
        if isinstance(ann, (HomogeneousTupleNode, HeterogeneousTupleNode)):
            raise NotImplementedError("Tuple kernel parameters are not supported yet")
        if isinstance(arg, (list, tuple)):
            # List-of-tensors kernel parameter (e.g. group GEMM's As/Bs/Cs):
            # all elements must be tensors with a shared ArrayConstraint.
            if not arg or not all(isinstance(t, torch.Tensor) for t in arg):
                raise TypeError(f"List kernel parameter must be a non-empty list of tensors, got {arg!r}")
            element = _array_constraint_from_tensor(arg[0])
            parameters.append(
                ListConstraint(
                    element,
                    alias_groups=(),
                    elements_may_alias=True,
                )
            )
        elif isinstance(arg, torch.Tensor):
            parameters.append(_array_constraint_from_tensor(arg))
        elif ann.constant:
            parameters.append(ConstantConstraint(value=arg))
        else:
            parameters.append(_scalar_constraint_from_value(arg))

    sig = KernelSignature(parameters, calling_convention)
    return sig.with_mangled_symbol(kernel._annotated_function.pyfunc.__name__)

def validate_mlir(mlir_path):
    subprocess.run(
        [
            "cuda-tile-translate",
            "--mlir-to-cudatilebc",
            str(mlir_path),
            "-o",
            "/dev/null",
        ],
        check=True,
    )

def emit_bytecode(kernel, kernel_args, output_path):
    signature = signature_from_args(
        kernel,
        kernel_args,
        CallingConvention.cutile_python_v2(),
    )
    export_kernel(
        kernel,
        [signature],
        output_path,
        gpu_code=get_sm_arch(),
        output_format="tileir_bytecode",
    )


def emit_mlir(bytecode_path, output_path):
    subprocess.run(
        [
            "cuda-tile-translate",
            "--cudatilebc-to-mlir",
            str(bytecode_path),
            "-o",
            str(output_path),
        ],
        check=True,
    )
    #validate_mlir(output_path)

def translate_tileir(mlir_path, output_path, cfg=None):

    # Load/store translation modes:
    # - Default: TMA everywhere (plain-loads=false, auto-plain-loads=false).
    # - plain-loads=true: plain masked loads/stores everywhere.
    # - auto-plain-loads=true: plain outside loops, TMA inside loops (recommended).
    # - Both enabled: plain-loads takes precedence, forcing plain loads/stores everywhere.

    pass_name = "convert-cuda-tile-to-triton"

    if cfg is not None:
        settings = {
            "true": "plain-loads=true",
            "false": "plain-loads=false",
            "auto": "auto-plain-loads=true",
        }
        pass_name += f"{{{settings[cfg.plain_loads]}}}"

    subprocess.run(
        [
            "triton-cuda-tile-opt",
            str(mlir_path),
            f"--pass-pipeline=builtin.module({pass_name},math-expand-ops{{ops=tanh}},reconcile-unrealized-casts)",
            "-o",
            str(output_path),
        ],
        check=True,
    )

def _kernel_source_hash(kernel) -> str:
    """Short hash of the kernel's source, to invalidate the cache on edits."""
    pyfunc = getattr(kernel, "_pyfunc", kernel)
    source = inspect.getsource(pyfunc)
    return hashlib.sha1(source.encode()).hexdigest()[:8]


def _kernel_cache_key(kernel_args, hints, cfg=None):
    parts = []

    for arg in kernel_args:
        if isinstance(arg, torch.Tensor):
            shape = "x".join(map(str, arg.shape))
            stride = "x".join(map(str, arg.stride()))
            dtype = str(arg.dtype).removeprefix("torch.")
            parts.append(f"{dtype}_{shape}_s{stride}")
        elif isinstance(arg, (list, tuple)):
            # List-of-tensors parameter: key on each element's metadata, not
            # on str(arg) (which embeds tensor contents and produces
            # megabyte-long, non-deterministic cache paths).
            parts.append("list[" + ";".join(
                _kernel_cache_key([t], None) if isinstance(t, torch.Tensor) else repr(t)
                for t in arg
            ) + "]")
        else:
            parts.append(str(arg))

    for name, value in sorted((hints or {}).items()):
        parts.append(f"{name}_{value}")

    parts.append(f"plain_loads_{cfg.plain_loads if cfg is not None else 'default'}")

    return ".".join(parts)



def _recommended_num_warps(ttir_path, max_warps=8, min_warps=4):
    """Pick num_warps from the largest tile in the translated TTIR.

    Rule of thumb: keep elements-per-thread <= 128 so register pressure stays
    below the spill threshold (a 32k-element tile at the default 4 warps
    spills to local memory and loses ~5x throughput). num_warps =
    clamp(max_tile_elems / 4096, 4, 8).
    """
    import re
    try:
        text = Path(ttir_path).read_text()
    except OSError:
        return min_warps
    max_elems = 0
    for m in re.finditer(r"tensor<([0-9x]+)x", text):
        dims = [d for d in m.group(1).split("x") if d]
        if dims:
            max_elems = max(max_elems, math.prod(int(d) for d in dims))
    if max_elems <= 0:
        return min_warps
    return max(min_warps, min(max_warps, -(-max_elems // 4096)))



def prepare_triton_kernel(kernel, kernel_args, hints=None, cfg=None):
    key = _kernel_cache_key(kernel_args, hints, cfg)

    src_hash = _kernel_source_hash(kernel)
    kernel_name = kernel._annotated_function.pyfunc.__name__
    gpu_code = get_sm_arch()

    cache_dir = get_cache_dir("tiletranslation", kernel_name)
    short_key = key if len(key) <= 180 else f"{key[:90]}...{key[-90:]}"
    key_hash = hashlib.sha1(key.encode()).hexdigest()[:16]
    base = cache_dir / f"{short_key}.{gpu_code}.{src_hash}.{key_hash}"

    bytecode_path = f"{base}.tilebc"
    mlir_path = f"{base}.tileir.mlir"
    ttir_path = f"{base}.ttir"

    if not Path(ttir_path).exists():
        tuned_kernel = kernel.replace_hints(**hints) if hints else kernel
        emit_bytecode(tuned_kernel, kernel_args, bytecode_path)
        emit_mlir(bytecode_path, mlir_path)
        translate_tileir(bytecode_path, ttir_path, cfg)

    options = {"num_ctas": hints["num_ctas"]} if hints and hints.get("num_ctas") is not None else {}
    options["num_warps"] = hints["num_worker_warps"] if hints and hints.get("num_worker_warps") is not None else _recommended_num_warps(ttir_path)
    options["num_stages"] = 1 #TODO: TRITON USES 3 BUT OOM FOR SHARED MEMORY. FIX.

    if (
        kernel_name == "_chunk_inter_recurrence_kernel"
        and triton.runtime.driver.active.get_current_target().backend == "xpu"
    ):
        from unittest.mock import patch
        from triton._C.libtriton import intel
        from triton.backends.intel.compiler import XPUBackend

        options["warp_size"] = 16

        original_annotate_module = XPUBackend.annotate_module
        original_make_llir = XPUBackend.make_llir

        def force_genisa(cls, mod, metadata, options):
            intel.set_is_lts(mod)
            return original_make_llir(mod, metadata, options)

        with patch.object(XPUBackend, "make_llir", classmethod(force_genisa)):
            compiled_kernel = triton.compile(ttir_path, options=options)
    else:
        compiled_kernel = triton.compile(ttir_path, options=options)

    Path(f"{base}.metadata.txt").write_text(str(compiled_kernel.metadata))
    Path(f"{base}.ttgir").write_text(str(compiled_kernel.asm["ttgir"]))
    Path(f"{base}.llir").write_text(str(compiled_kernel.asm["llir"]))

    return compiled_kernel


_compiled_kernel_cache = {}


def launch(stream, grid, kernel, kernel_args):
    translator_cfg = None #TODO: Load config from environment
    _ensure_allocator()
    name = kernel._annotated_function.pyfunc.__name__
    with stream:
        target_hints = kernel._compiler_options.hints_by_target()
        hints = target_hints["default"] | target_hints.get(get_sm_arch(), {})
        cache_key = (
            kernel,
            stream.device,
            get_sm_arch(),
            _kernel_cache_key(kernel_args, hints, translator_cfg),
        )
        compiled = _compiled_kernel_cache.get(cache_key)

        if compiled is None:
            compiled = prepare_triton_kernel(kernel, kernel_args, hints, translator_cfg)
            _compiled_kernel_cache[cache_key] = compiled

        grid = tuple(grid) + (1,) * (3 - len(grid))
        compiled[grid](*_launch_args(kernel, kernel_args))
        return compiled

def invoke_triton_kernel(stream, grid, kernel, *kernel_args, hints=None, cfg=None):
    _ensure_allocator()
    if len(kernel_args) == 1 and isinstance(kernel_args[0], tuple):
            kernel_args = kernel_args[0]

    with stream:
        device = next(
            (str(arg.device) for arg in kernel_args if isinstance(arg, torch.Tensor)),
            None,
        )

        key = (
            kernel,
            device,
            get_sm_arch(),
            _kernel_cache_key(kernel_args, hints, cfg),
        )

        compiled = _compiled_kernel_cache.get(key)

        if compiled is None:
            compiled = prepare_triton_kernel(kernel, kernel_args, hints, cfg)
            _compiled_kernel_cache[key] = compiled

        grid = tuple(grid) + (1,) * (3 - len(grid))

        compiled[grid](*_launch_args(kernel, kernel_args))
        return compiled

def dummy():
    return nullcontext()

def multi_processor_count():
    if torch.backends.mps.is_available():
        return torch.backends.mps.get_core_count()
    elif torch.xpu.is_available():
        return torch.xpu.get_device_properties(0).max_compute_units
    elif torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).multi_processor_count
    else:
        raise RuntimeError("No supported GPU backend available for multi_processor_count")


import collections

# Deserializer tables must outlive the async launch that consumes them: the
# launcher drops its args tuple right after enqueue, and a later allocation
# (e.g. autograd workspace) may reuse the freed memory while the kernel is
# still running -> misaligned/garbage reads. A bounded ring of references
# keeps the last tables alive; entries older than 128 launches are long done.
_LIVE_TABLES = collections.deque(maxlen=128)


def _list_descriptor_table(tensors: list) -> torch.Tensor:
    """Serialize a list-of-tensors kernel parameter for the exported Triton kernel.

    The cuTile exporter lowers a list parameter to a device-side int64
    *descriptor table* plus the element count: the exported Triton signature
    is ``(ptr<i64>, i32)``, and the kernel indexes the table with
    ``make_tensor_descriptor ptr, [count, 1 + 2*ndim], strides=[1+2*ndim, 1]``,
    one row per tensor: ``[data_ptr, *shape, *strides]`` (5 columns for 2-D
    tensors — matches the ``?x5xi64`` view in the generated TTIR).
    """
    if not tensors or not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError(f"List kernel parameter must be a non-empty list of tensors, got {tensors!r}")
    ndim = tensors[0].ndim
    if any(t.ndim != ndim for t in tensors):
        raise TypeError("List kernel parameter tensors must all have the same rank")
    flat = []
    for t in tensors:
        flat.append(t.data_ptr())
        flat.extend(t.shape)
        flat.extend(t.stride())
    table = torch.tensor(flat, dtype=torch.int64, device=tensors[0].device)
    _LIVE_TABLES.append(table)
    return table


def _launch_args(kernel, kernel_args):
    args = []

    for ann, arg in zip(kernel._annotated_function.parameter_annotations, kernel_args):
        if ann.constant:
            continue

        if isinstance(arg, (list, tuple)):
            # List-of-tensors parameter: the exported kernel takes the
            # serialized descriptor table + the element count.
            args.append(_list_descriptor_table(arg))
            args.append(len(arg))
        elif isinstance(arg, torch.Tensor):
            args.extend((arg, *arg.shape, *arg.stride()))
        else:
            args.append(arg)

    return tuple(args)


def exhaustive_search(
    configs, stream, grid_fn, kernel, args_fn, hints_fn=None, *,
    quiet=False,
    single_run_timeout_sec=None,
    flush_l2=True
):
    if hints_fn is None:
        # Match cuda.tile.tune's contract: no hints → default hints (empty).
        hints_fn = lambda cfg: {}
    translation_cfg = None
    best_time = float("inf")
    best_cfg = None
    best_kernel = None

    for cfg in configs:
        kernel_args = args_fn(cfg)
        hints = hints_fn(cfg)

        grid = grid_fn(cfg)

        # args may pass tensors wrapped in lists (e.g. group GEMM's
        # group_A/group_B/group_C); find the first real tensor for the device.
        first_tensor = next(
            (a for a in kernel_args if isinstance(a, torch.Tensor)),
            None,
        )
        if first_tensor is None:
            first_tensor = next(
                (
                    t
                    for arg in kernel_args
                    if isinstance(arg, (list, tuple))
                    for t in arg
                    if isinstance(t, torch.Tensor)
                ),
                None,
            )
        if first_tensor is None:
            raise TypeError(
                f"exhaustive_search: no torch.Tensor found in kernel_args ({type(kernel_args[0])} first)"
            )
        device_module = getattr(torch, first_tensor.device.type)

        with device_module.stream(stream):
            compiled = invoke_triton_kernel(
                stream, grid, kernel, *kernel_args, hints=hints, cfg=translation_cfg
            )

            time_ms = triton.testing.do_bench(
                lambda: invoke_triton_kernel(
                    stream, grid, kernel, *kernel_args, hints=hints, cfg=translation_cfg
                )
            )

        if time_ms < best_time:
            best_time = time_ms
            best_cfg = cfg
            best_kernel = compiled

    return SimpleNamespace(
        best=SimpleNamespace(config=best_cfg, mean_us=best_time * 1000),
        kernel=best_kernel,
    )


def _allocate_scratch(size, alignment, stream):
    device = triton.runtime.driver.active.get_active_torch_device()
    return torch.empty(size, dtype=torch.uint8, device=device)


triton.set_allocator(_allocate_scratch)


def _ensure_allocator():
    """Make Triton's scratch allocator visible in the current context.

    ``triton.set_allocator`` stores the allocator in a ``ContextVar``: values
    set at import time (main thread) are invisible to *other* threads —
    notably autograd's backward worker threads, which start with fresh
    contexts and therefore hit the NullAllocator ("no allocator was set").
    Re-setting it here (cheap, idempotent) pins the allocator into whichever
    context is launching the kernel.
    """
    from triton.runtime._allocation import _allocator

    if isinstance(_allocator.get(), triton.runtime._allocation.NullAllocator):
        _allocator.set(_allocate_scratch)
