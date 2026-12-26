"""Array backend for the 3D code: CuPy on a CUDA GPU when available, otherwise NumPy on the CPU."""

from typing import Any, Tuple

import numpy as np


def get_backend(prefer_gpu: bool = True) -> Tuple[Any, bool, str]:
    """Return ``(xp, on_gpu, description)``.

    The GPU path reuses SPHERA's CUDA initialisation (DLL search paths, NVRTC checks) so the 3D code sees exactly
    the same device the 1D code uses. Any failure falls back to NumPy.
    """
    if prefer_gpu:
        try:
            from sphera import gpu_kernels as _gk

            if _gk.gpu_available():
                cp = _gk._cp
                cp.zeros(1, dtype=cp.float64).sum()  # force context creation now
                limit_gpu_memory_pool(cp)
                return cp, True, f"GPU: {_gk.get_gpu_info()}"
        except Exception as exc:  # pragma: no cover - depends on the machine
            return np, False, f"CPU - GPU unavailable: {type(exc).__name__}: {exc}"
        return np, False, "CPU - no usable CUDA GPU"
    return np, False, "CPU - GPU disabled in the configuration"


# fraction of the GPU memory free at the start that CuPy's memory pool may hold
GPU_POOL_FRACTION = 0.95


def limit_gpu_memory_pool(cp) -> None:
    """Cap CuPy's memory pool below the physical GPU memory. The pool keeps freed blocks for reuse; blocks of
    different sizes (radiative-transfer chunks, hydro temporaries) can make it hold more than the GPU has. On
    Windows the driver then does not fail but places the excess in system RAM ("sysmem fallback"), and every
    kernel touching it waits on PCIe: the GPU runs at a fraction of its speed (seen at 240^3: 25 s instead of
    ~2 s per step). With a limit, CuPy releases its cached blocks when it reaches it, and a model that really
    does not fit stops with an out-of-memory error instead of running slowly."""
    pool = cp.get_default_memory_pool()
    # the cap set here is remembered in the cupy module: Spyder re-imports this module at every run, and a cap from
    # an earlier run (computed while the GPU was fuller) would then be taken for the user's own (until 2026-12-25)
    if pool.get_limit() > 0 and pool.get_limit() != getattr(cp, "_sphera_pool_limit", 0):    # set by the user: keep it
        return
    # (re)computed at every run start, after release_memory(): memory held by an earlier run in this process
    # (e.g. a Spyder console) is free again and counts
    free, _ = cp.cuda.runtime.memGetInfo()
    limit = int(GPU_POOL_FRACTION * (free + pool.free_bytes() + pool.used_bytes()))
    pool.set_limit(size=limit)
    cp._sphera_pool_limit = pool.get_limit()


def release_memory() -> str:
    """Free the memory earlier runs in this Python process may still hold, at the start of every run, new or
    continued (sphera.memory.release_memory, shared with the 1D code); returns a report line."""
    from sphera.memory import release_memory as _release

    return _release("[3D]")


def sim_time_str(t: float) -> str:
    """Simulated time as days, hours, minutes and seconds, e.g. '0d 00h 03m 19.6s' or '3726d 05h 12m 03.0s'."""
    t = max(float(t), 0.0)
    d, rest = divmod(t, 86400.0)
    h, rest = divmod(rest, 3600.0)
    m, s = divmod(rest, 60.0)
    if s >= 59.95:                                   # avoid '60.0s' from rounding
        s, m = 0.0, m + 1
        if m >= 60:
            m, h = 0, h + 1
            if h >= 24:
                h, d = 0, d + 1
    return f"{int(d)}d {int(h):02d}h {int(m):02d}m {s:04.1f}s"


def total_time_line(seconds: float, steps: int, steps_before: int = 0, restarted: bool = False) -> str:
    """Closing line of a run: wall-clock time of the whole model calculation (tables, starting model, time steps,
    frames and video) as h:mm:ss, with the time per step."""
    s = int(round(seconds))
    n = max(int(steps) - int(steps_before), 0)
    per = f", {seconds / n:.3g} s per step over {n:,} steps" if n > 0 else ""
    note = " (this session since the restart)" if restarted else ""
    return (f"[3D] Total time for this model{note}: {s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d} "
            f"(h:mm:ss, {seconds:.1f} s wall clock{per})")


def to_numpy(a: Any) -> np.ndarray:
    """Copy a backend array to a NumPy array (no-op for NumPy input)."""
    return a.get() if hasattr(a, "get") else np.asarray(a)
