# group_gemm / list-params: device-side descriptor misalignment

## TL;DR
TileGym's `_launch_args` was wrong for list-of-tensor parameters and is now
fixed (device-side i64 descriptor table + element count — verified working
end-to-end with a minimal kernel). The remaining failure for group_gemm is a
**triton-cuda-tile-opt (converter) bug**: when a list element is accessed
inside an `scf.for` loop, the converter emits the TMA device-descriptor path
with `@global_smem` declared **`align 16`**, but CUDA's
`tensormap`/`cp_fenceproxy` TMA path requires the shared-memory tensormap to
be **128-byte aligned**. Unrolled (loop-free) accesses of the same list get a
plain-pointer lowering and work fine.

## TileGym side — FIXED (src/tilegym/ops/tiletranslation/translator.py)

`_launch_args` previously expanded a list param as individual tensors; the
exported kernel expects the serialized table. Now:

- `_list_descriptor_table(tensors)`: builds an int64 device tensor, one row
  per tensor `[data_ptr, *shape, *strides]` (row width `1 + 2*ndim`; 5 for
  2-D), plus appends `len(tensors)` as the count argument. Matches the
  exported TTIR: `tt.make_tensor_descriptor %arg0, [%arg1, 5], [5, 1] :
  <i64>, <1x8xui64>` where the kernel loads a `?x5xi64` view.
- Tables are kept alive in a bounded ring (`_LIVE_TABLES`, deque maxlen=128)
  so an async launch never reads freed memory.

Verified with a minimal list kernel (`/tmp/opencode/min_list_test.py`):
3 groups of 4x4 f32, one block per group, values round-trip exactly.

## Converter bug — minimal repro

```python
# /tmp/opencode/min_loop_probe.py (kernel body)
@ct.kernel
def _loop2(As, Out, TILE: ct.Constant[int]):
    for g in range(2):
        t = ct.load(As[g], index=(0,0), shape=(TILE,TILE), ...)
        ct.store(Out, index=(g,0,0), tile=...)

@ct.kernel
def _unroll2(As, Out, TILE: ct.Constant[int]):
    t0 = ct.load(As[0], ...); ct.store(Out, index=(0,0,0), ...)
    t1 = ct.load(As[1], ...); ct.store(Out, index=(1,0,0), ...)
```
Run via TileGym's pipeline (`/tmp/opencode/min_unroll.py`):
- `_unroll2` → **PASS** (converter lowers to plain `tt.load/tt.store` on
  `ptr<ptr<f32>>`; no descriptors, no shared memory)
- `_loop2`  → **CUDA error: misaligned address**, reproducible 100%

compute-sanitizer on `_loop2`:
```
========= Misaligned shared or local address
=========     at _loop2_... in ...ttir:53
```
→ line 53 of the generated TTIR is `tt.descriptor_store %3[...]` — the TMA
store whose tensormap was materialized in shared memory.

### The generated code
`_loop2.ttir` (crashing) uses the TMA device-descriptor path:
```
%0 = tt.make_tensor_descriptor %arg0, [%arg1, 5], [5, 1] : <i64>, <1x8xui64>  // list table
...
scf.for %arg9 = ...
  %4  = tt.descriptor_load %0[%arg9, 0] : tensordesc<1x8xui64> -> tensor<1x8xi64>   // read row g
  ...
  %22 = tt.make_tensor_descriptor %20, [%17, %18], [%21, 1] : <f32>, <4x4xf32>      // per-group desc FROM TABLE VALUES
  %23 = tt.descriptor_load %22[0, 0] : tensordesc<4x4xf32> -> tensor<4x4xf32>
  tt.descriptor_store %3[%arg9, 0, 0], %24 : ...
```
`_unroll2.ttir` (working) has **zero** descriptor ops — everything is plain
`tt.load/tt.store`.

### The defect in the emitted LLVM (loop2 .llir)
```
@global_smem = external addrspace(3) global [0 x i8], align 16
...
; tensormap is BUILT in shared memory at @global_smem + 0..
tail call void asm "... tensormap.replace.tile.global_address.shared::cta.b1024.b64 [ $0 + 0 ], $1; ..." (ptr addrspace(3) @global_smem, ...)
...
; and the fenceproxy copy:
tail call void asm "... tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [ $0 + 0 ], [ $1 + 0 ], 0x80; ..."
```
`@global_smem` is declared `align 16`, but a TMA tensormap is a 128-byte
object requiring **128-byte alignment** (CUDA: `cuTensorMapEncodeTiled`
requires 64B minimum, and the proxy-copy `0x80 = 128` fence is explicitly
128B). Triton's normal device-TMA path declares/uses shared scratch with
128B alignment; here the external `@global_smem` (align 16) is used for the
tensormap → misaligned shared access at runtime. The mbarrier at
`@global_smem + 64` (also in the IR) additionally assumes the descriptor
region is ≥128B and 8B-aligned — consistent with a missing 128B alignment
guarantee.

Note the data alignment is NOT the issue: reproduced with every `As[i]` a
fresh 256B-aligned allocation (`min_align.py` — still crashes).

## Where the fix goes — Triton-to-tile-IR (convert-cuda-tile-to-triton)

When the converter emits shared-memory-backed device descriptors
(`tt.make_tensor_descriptor` created from runtime values inside/around
loops), the shared scratch it references must be declared with **align 128**
(or the tensormap must be placed in a dedicated 128B-aligned region — e.g.
Triton's own `global_scratch`-style allocation used by `tt.descriptor_*`).
I.e. in the pattern above, either:
1. declare `@global_smem ... align 128` when it will hold a tensormap, or
2. route the on-device descriptor through Triton's standard TMA scratch
   allocation instead of the external `@global_smem` symbol.

A secondary observation: the converter lowers the *same source op pattern*
to two different paths depending on whether the index is loop-variant
(TMA-descriptor path, broken) or constant (plain pointer path, working).
Even after the alignment fix, the inconsistency may cause perf surprises but
not correctness.

## Impact
- 16 group_gemm tests fail solely on this (after TileGym's `_launch_args`
  fix they now reach the kernel: the `TypeError`/NameError era is gone).
- Any future op whose cuTile kernel indexes a list parameter inside a loop
  hits the same bug. (Persistent-schedule kernels are exactly that pattern,
  so this blocks a whole class.)

## Repro bundle
- `/tmp/opencode/min_unroll.py`      — unrolled (PASS) vs loop (CRASH)
- `/tmp/opencode/min_loop_probe.py`  — compute-sanitizer target
- `/tmp/opencode/min_align.py`       — rules out data misalignment
- artifacts: `~/.cache/tilegym/tiletranslation/_loop2/*` (ttir/llir/ptx
  cache of the crashing kernel), `_unroll2/*` (working)
