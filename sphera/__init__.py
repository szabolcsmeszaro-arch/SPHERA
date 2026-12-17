"""SPHERA: 1D Spherical Opacity-Sampling Stellar Model Atmosphere Package."""

__version__ = "2.1.0"


def _configure_numba_cache() -> None:
    """Point Numba's on-disk JIT cache (``cache=True`` kernels) at a folder keyed by the package source.

    Numba only invalidates a cached kernel when its own file changes, not when an imported constant or a
    jitted callee in another module changes. Hashing every ``sphera/*.py`` file into the folder name makes
    any source edit start from a fresh cache. Base folder: ``SPHERA_NUMBA_CACHE_DIR`` or ``<repo>/.numba_cache``.
    """
    import hashlib
    import os
    import shutil
    import sys

    try:
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.sha256()
        for name in sorted(os.listdir(pkg_dir)):
            if name.endswith(".py"):
                h.update(name.encode("utf-8"))
                with open(os.path.join(pkg_dir, name), "rb") as fh:
                    h.update(fh.read())
        key = h.hexdigest()[:16]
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
            if d != key and len(d) == 16 and all(c in "0123456789abcdef" for c in d)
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
from .constants import PLANE_PARALLEL_LOGG_MIN
from .convection_hse import ALPHA_MLT, magic2015_alpha_mlt, resolve_alpha_mlt, resolve_geometry
from .marcs_io import parse_and_validate_marcs, write_marcs_model
from .runner import (
    SPHERA_HOME,
    calculate_model_atmosphere,
    clear_reused_tables,
    default_output_stem,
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
    "magic2015_alpha_mlt",
    "resolve_alpha_mlt",
    "resolve_geometry",
    "PLANE_PARALLEL_LOGG_MIN",
    "calculate_model_atmosphere",
    "default_output_stem",
    "resolve_output_dir",
    "SPHERA_HOME",
    "clear_reused_tables",
    "solve_model_atmosphere",
    "write_atlas9_model",
    "parse_and_validate_atlas9",
    "write_marcs_model",
    "parse_and_validate_marcs",
]
