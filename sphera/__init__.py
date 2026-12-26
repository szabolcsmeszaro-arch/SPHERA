"""SPHERA: 1D Spherical Opacity-Sampling Stellar Model Atmosphere Package."""

__version__ = "2.1.0"


def _configure_numba_cache() -> None:
    """Point Numba's on-disk JIT cache (``cache=True`` kernels) at a folder keyed by the kernel source.

    Numba only invalidates a cached kernel when its own file changes, not when an imported constant or a
    jitted callee in another module changes. The folder name is therefore a hash of every module that can affect
    compiled code: the modules that define Numba kernels (``@njit`` / ``@jit``) plus, transitively, every
    ``sphera`` module they import from (module-level constants and arrays are frozen into the compiled code).
    Edits to other modules (solver, runner, I/O, GPU kernels, ...) keep the compiled cache, so only a change to
    kernel code or to what it depends on triggers a recompile. Base folder: ``SPHERA_NUMBA_CACHE_DIR`` or
    ``<repo>/.numba_cache``.

    Numba < 0.56 stores the thread count (``NUMBA_NUM_THREADS``) inside each cached parallel kernel; running such a
    kernel with more threads than it was compiled for crashes with a segmentation fault. With those versions the
    folder name therefore also carries the thread count (``<hash>_t<threads>``), so each ``cpu_cores`` setting
    gets its own compiled kernels.
    """
    import hashlib
    import os
    import re
    import shutil
    import sys

    try:
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        sources = {}
        for name in sorted(os.listdir(pkg_dir)):
            if name.endswith(".py") and name != "__init__.py":
                with open(os.path.join(pkg_dir, name), "rb") as fh:
                    sources[name[:-3]] = fh.read()
        jit_re = re.compile(rb"^[ \t]*@(?:numba\.)?(?:njit|jit)\b", re.M)
        imp_re = re.compile(rb"^[ \t]*from[ \t]+(?:\.|sphera\.)(\w+)[ \t]+import|^[ \t]*from[ \t]+(?:\.|sphera)[ \t]+import[ \t]+([\w, \t]+)", re.M)

        def _deps(mod):
            out = set()
            for m in imp_re.finditer(sources[mod]):
                names = [m.group(1)] if m.group(1) else [n.strip() for n in m.group(2).split(b",")]
                out.update(n.decode() for n in names if n and n.decode() in sources)
            return out

        todo = [m for m, src in sources.items() if jit_re.search(src)]
        needed = set()
        while todo:
            mod = todo.pop()
            if mod not in needed:
                needed.add(mod)
                todo.extend(_deps(mod) - needed)
        h = hashlib.sha256()
        for mod in sorted(needed):
            h.update(mod.encode("utf-8"))
            h.update(sources[mod])
        key = h.hexdigest()[:16]
        try:
            import numba
            from numba.core import config as _nb_cfg

            nb_ver = tuple(int(x) for x in re.findall(r"\d+", numba.__version__)[:2])
            if nb_ver < (0, 56):
                key += f"_t{int(_nb_cfg.NUMBA_NUM_THREADS)}"
        except Exception:  # Numba missing or unusual version string: pure-Python kernels, no cache needed
            pass
        base = os.environ.get("SPHERA_NUMBA_CACHE_DIR") or os.path.join(os.path.dirname(pkg_dir), ".numba_cache")
        cache_dir = os.path.join(base, key)
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = cache_dir
        if "numba" in sys.modules:  # numba imported before sphera: update its already-read config too
            from numba.core import config as _nb_config

            _nb_config.CACHE_DIR = cache_dir
        # Keep the 3 most recently used source-version caches; drop older ones (all regenerable).
        old = [
            os.path.join(base, d)
            for d in os.listdir(base)
            if d != key and re.fullmatch(r"[0-9a-f]{16}(_t\d+)?", d)
        ]
        old.sort(key=os.path.getmtime, reverse=True)
        for path in old[2:]:
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass  # read-only checkout etc.: Numba falls back to its default cache location


_configure_numba_cache()

from .abundances import (
    SOLAR_C12_C13,
    SOLAR_O16_O18,
    SOLAR_TI_ISOTOPES,
    AbundanceTable,
    build_abundances,
)
from .atlas9_io import parse_and_validate_atlas9, write_atlas9_model
from .solar_abundances import (
    DEFAULT_SOLAR_MIXTURE,
    SOLAR_MIXTURES,
    describe_solar_mixtures,
    resolve_solar_mixture,
    solar_log_eps,
)
from .constants import PLANE_PARALLEL_LOGG_MIN
from .convection_hse import ALPHA_MLT, magic2015_alpha_mlt, resolve_alpha_mlt, resolve_geometry
from .marcs_io import parse_and_validate_marcs, write_marcs_model
from .version import PHYSICS_VERSION
from .runner import (
    SPHERA_HOME,
    calculate_model_atmosphere,
    clear_reused_tables,
    default_output_stem,
    output_physics_version,
    resolve_output_dir,
)
from .solver import AtmosphereModel, solve_model_atmosphere

__all__ = [
    "__version__",
    "AtmosphereModel",
    "AbundanceTable",
    "ALPHA_MLT",
    "SOLAR_C12_C13",
    "SOLAR_O16_O18",
    "SOLAR_TI_ISOTOPES",
    "build_abundances",
    "DEFAULT_SOLAR_MIXTURE",
    "SOLAR_MIXTURES",
    "describe_solar_mixtures",
    "resolve_solar_mixture",
    "solar_log_eps",
    "magic2015_alpha_mlt",
    "resolve_alpha_mlt",
    "resolve_geometry",
    "PLANE_PARALLEL_LOGG_MIN",
    "calculate_model_atmosphere",
    "default_output_stem",
    "output_physics_version",
    "PHYSICS_VERSION",
    "resolve_output_dir",
    "SPHERA_HOME",
    "clear_reused_tables",
    "solve_model_atmosphere",
    "write_atlas9_model",
    "parse_and_validate_atlas9",
    "write_marcs_model",
    "parse_and_validate_marcs",
]
