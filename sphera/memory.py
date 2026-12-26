"""Free the memory (GPU and RAM) that earlier models of the same Python process still hold, at the start of a new one."""

import gc
import os
import sys
import types


def _clear_stopped_runs() -> int:
    """Drop what earlier runs that were stopped or failed left behind; returns the number of their functions.

    An error keeps its traceback, and the traceback every function it passed through with its local variables: the
    opacity tables, the hydro state and the radiative-transfer buffers, GBs of GPU memory. Interactive consoles
    (Spyder, Jupyter) store the last error in several places (sys.last_exc, IPython's traceback printer, ...), which
    differ between their versions. So instead of the places, the errors and tracebacks themselves are looked up:
    * the local variables of SPHERA's functions in them, and of everything these called (NumPy, CuPy, ...), are
      deleted. Functions that are still running are not touched (frame.clear() refuses them);
    * the tracebacks are cut where they enter SPHERA, because an emptied inner function still refers to the variables
      of the function around it (the solver's opacity engine).
    The user's own scripts and variables in the traceback are left as they are."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    roots = tuple(os.path.normcase(os.path.join(here, d)) + os.sep for d in ("sphera", "sphera3d"))

    def ours(tb):
        return tb is not None and os.path.normcase(os.path.abspath(tb.tb_frame.f_code.co_filename)).startswith(roots)

    objs = gc.get_objects()
    excs = [o for o in objs if isinstance(o, BaseException)]
    tbs = [o for o in objs if isinstance(o, types.TracebackType)]
    del objs
    inside = {}                                          # every traceback entry from the first SPHERA function on
    for tb in tbs:
        if ours(tb):
            while tb is not None and id(tb) not in inside:
                inside[id(tb)] = tb
                tb = tb.tb_next
    for tb in inside.values():
        try:
            tb.tb_frame.clear()
        except RuntimeError:                             # still running
            pass
    for tb in tbs:
        if tb.tb_next is not None and (id(tb) in inside or id(tb.tb_next) in inside):
            tb.tb_next = None
    for e in excs:
        if e.__traceback__ is not None and id(e.__traceback__) in inside:
            e.__traceback__ = None
    return len(inside)


def release_memory(prefix: str = "[Setup]", keep_reused_tables: bool = False) -> str:
    """Free the memory previous models in this Python process may still hold; called at the start of every model (1D
    and 3D, new or continued). Returns a report line.

    * Runs that were stopped (Ctrl+C / Spyder's stop button) or failed: see _clear_stopped_runs.
    * The opacity tables kept for the next model of a grid (reuse_tables=True), unless ``keep_reused_tables``.
    * Unreachable Python objects (reference cycles): gc.collect().
    * CuPy's memory pools: cached device memory and pinned host memory are returned to the driver / system, and
      the FFT plan cache is emptied.
    Memory of other processes (e.g. a second console still holding a run) and arrays in the user's own variables
    cannot be freed from here; the report says how much of the GPU they use."""
    cp = sys.modules.get("cupy")
    held = 0
    try:
        held = cp.get_default_memory_pool().total_bytes() if cp is not None else 0
    except Exception:
        pass
    for name in ("last_traceback", "last_value", "last_type", "last_exc"):
        if getattr(sys, name, None) is not None:
            setattr(sys, name, None)
    _clear_stopped_runs()
    runner = sys.modules.get("sphera.runner")
    if runner is not None and not keep_reused_tables:
        runner.clear_reused_tables()
    n_obj = gc.collect()
    parts = [f"Python garbage collected ({n_obj} objects)"]
    if cp is not None:
        try:
            pool = cp.get_default_memory_pool()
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
            parts.append(f"GPU memory released {max(held - still, 0) / 1e9:.2f} GB (CuPy pool), {pinned_n} pinned host "
                         f"block(s); GPU free {free / 1e9:.2f} of {total / 1e9:.2f} GB")
            if still > 0.1e9:
                parts.append(f"{still / 1e9:.2f} GB of GPU arrays are kept " + (
                    "(opacity tables of the previous grid model, reused if they fit this one)" if keep_reused_tables
                    else "by variables of this Python session (delete them or restart the console to free them)"))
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
    return f"{prefix} Memory cleared at the start: " + "; ".join(parts)
