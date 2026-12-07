# TLE Technical Reference

Verified quickstart, contracts, and source file map. Authoritative rules live in the implementation files listed below.

## 1. Minimal 1D Local Staging Kernel Pattern

```python
import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def tle_axpy_kernel(x_ptr, y_ptr, out_ptr, n, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    smem = tle.gpu.alloc(
        [BLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False
    )
    ptrs = tle.gpu.local_ptr(smem, (tl.arange(0, BLOCK),))
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(ptrs, x, mask=mask)
    z = tl.load(ptrs, mask=mask, other=0.0) * alpha + y
    tl.store(out_ptr + offs, z, mask=mask)
```

Use `tle.gpu.copy` for explicit descriptor/TMA transfers; use `local_ptr + tl.load/store` for custom indexing. Dump compiled IR via `kernel.warmup(..., grid=grid).asm.get("ttgir")` / `.get("ptx")`.

## 2. Core Source Locations

- **Python API & semantics**: `python/triton/experimental/tle/language/gpu/core.py`, `python/triton/experimental/tle/language/gpu/semantic.py`, `python/triton/experimental/tle/grid_barrier_runtime.py` (pure-Python host launch contract).
- **IR & verifier**: `third_party/tle/dialect/include/IR/TleOps.td`, `third_party/tle/dialect/lib/IR/Ops.cpp` (`LocalPointersOp::verify`).
- **Lowering & passes**: `third_party/tle/dialect/lib/Conversion/TleToLLVM/LocalPointersOpToLLVM.cpp`, `third_party/tle/dialect/lib/Transforms/TleSelectEncodings.cpp`, `third_party/tle/dialect/lib/Transforms/TleInsertLocalPointerBarriers.cpp`, `third_party/nvidia/backend/compiler.py`, `third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/TritonGPUToLLVM.cpp`.
- **Tests**: `python/test/tle/unit/`, `python/test/tle/integration/`, `third_party/<backend>/python/test/`.

> Note: Importing `triton.experimental.tle` triggers `triton._C` on builds without compiled native bindings; pure-Python runtime unit tests should load the module file directly via `importlib.util` if running without a compiled Triton binary.

## 3. Tuning & Pipeline Invariants

- Do not reorder the NVIDIA TTGIR local-pointer pass sequence in `third_party/nvidia/backend/compiler.py` (`early_assign_memory_space` → `select_encodings` → `insert_local_pointer_barriers` → `optimize_local_pointer_loads` → `optimize_local_pointer_stores`) without proof and tests.
- Tune one parameter per trial (priority: tile sizes → `num_warps` → `num_stages` → `copy` vs load/store → layout). Stop after 3 consecutive no-gain trials.
