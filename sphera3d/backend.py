"""Array backend for the 3D code: CuPy on a CUDA GPU when available, otherwise NumPy on the CPU."""

import sys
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
    global _POOL_LIMIT
    pool = cp.get_default_memory_pool()
    if pool.get_limit() > 0 and pool.get_limit() != _POOL_LIMIT:    # set by the user: keep it
        return
    # (re)computed at every run start, after release_memory(): memory held by an earlier run in this process
    # (e.g. a Spyder console) is free again and counts
    free, _ = cp.cuda.runtime.memGetInfo()
    _POOL_LIMIT = int(GPU_POOL_FRACTION * (free + pool.free_bytes() + pool.used_bytes()))
    pool.set_limit(size=_POOL_LIMIT)


_POOL_LIMIT = 0         # the cap last set by limit_gpu_memory_pool (0 = none)


def release_memory() -> str:
    """Free the memory a previous run in this Python process may still hold, at the start of every run; returns
    a report line.

    * The last exception: after a run that was stopped (Ctrl+C / Spyder's stop button) or failed, the interactive
      console keeps the error's traceback (sys.last_traceback / sys.last_exc), and with it every array of the
      stopped run (hydro state, radiative-transfer buffers: GBs of GPU memory). Cleared here.
    * Unreachable Python objects (reference cycles): gc.collect().
    * CuPy's memory pools: cached device memory and pinned host memory are returned to the driver / system, and
      the FFT plan cache is emptied.
    Memory of other processes (e.g. a second console still holding a run) cannot be freed from here; the report
    says how much of the GPU they use."""
    import gc

    for name in ("last_traceback", "last_value", "last_type", "last_exc"):
        if getattr(sys, name, None) is not None:
            setattr(sys, name, None)
    n_obj = gc.collect()
    parts = [f"Python garbage collected ({n_obj} objects)"]
    cp = sys.modules.get("cupy")
    if cp is not None:
        try:
            pool = cp.get_default_memory_pool()
            held = pool.total_bytes()
            pool.free_all_blocks()
            pinned = cp.get_default_pinned_memory_pool()
            pinned_n = pinned.n_free_blocks()
            pinned.free_all_blocks()
            try:
                cp.fft.config.get_plan_cache().clear()
            except Exception:
                pass
            still = pool.total_bytes()          # blocks still in use (referenced) after the clean-up
            free, total = cp.cuda.runtime.memGetInfo()
            parts.append(f"GPU memory released {(held - still) / 1e9:.2f} GB (CuPy pool), {pinned_n} pinned host "
                         f"block(s); GPU free {free / 1e9:.2f} of {total / 1e9:.2f} GB")
            other = total - free - still
            if other > 0.25 * total:
                parts.append(f"NOTE: {other / 1e9:.1f} GB of the GPU is used by other processes (e.g. another "
                             "Python console still holding a run): close them to give this run the whole GPU")
        except Exception as exc:                 # no usable GPU: nothing to free there
            parts.append(f"GPU not cleared ({type(exc).__name__})")
    try:
        import psutil

        vm = psutil.virtual_memory()
        rss = psutil.Process().memory_info().rss
        parts.append(f"system RAM available {vm.available / 1e9:.1f} of {vm.total / 1e9:.1f} GB "
                     f"(this process {rss / 1e9:.2f} GB)")
    except Exception:
        pass
    return "[3D] Memory cleared at the start: " + "; ".join(parts)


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
