"""Continue a run from its last snapshot (RunConfig.continue_run): find it and check that it belongs to the parameters.

Every snapshot carries the parameters of its run (key ``params``, a JSON string, since 2026-12-22). For older snapshots
the parameters printed at the start of the run (run.log) and the grid are compared instead.
"""

import glob
import json
import math
import os
import re
import zipfile
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sphera.version import PHYSICS_VERSION

# parameters that define the model: a snapshot is continued only if all of them agree with the current ones
_STAR = ("teff", "logg", "m_h", "alpha_m", "c_m", "o_m", "vmicro", "mass_msun", "c12_c13", "o16_o18", "solar_abundances",
         "molecules", "resolving_power", "bin_edges", "opacity_logT", "opacity_logP", "alpha_mlt", "s_bottom",
         "nx", "ny", "nz", "rt_ray_sampling", "hydro_scheme", "perturbation_kms", "seed")
_BOX = ("Lx", "Ly", "z_bottom", "z_top", "dz_ratio_deep", "dz_ratio_top", "dz_width_deep", "dz_width_top",
        "dz_plateau_top", "rt_geometry", "n_mu", "n_phi", "bottom_boundary", "bottom_mlt_alpha",
        "radial_damping_time", "rad_energy_conserving")
_BOX_CLOSED = ("bottom_relax_depth", "bottom_relax_time")
_GLOBAL = ("global_box_half_width", "core_radius", "luminosity_lsun", "envelope_mass_fraction", "global_self_gravity",
           "global_n_rays", "global_radial_damping", "core_drag_time", "core_relax_time")
# numerical settings that may be changed on the way: a difference is only reported. (Run length, relaxation test, frames,
# plots, videos, CPU/GPU, rt_precision are not compared at all.)
_MAY_CHANGE = ("cfl", "recenter_photosphere", "recenter_tol", "recenter_every")
_SKIP = ("out_root", "work_dir", "cache_dir")                        # folders: not stored in the snapshots


def snapshot_params(cfg, model: str) -> str:
    """The run's parameters (as given by the user) and its model type, for the snapshot key ``params``."""
    d = {k: v for k, v in asdict(cfg).items() if k not in _SKIP}
    d["model"] = model
    if model == "star-in-box":          # snapshots without this key (until 2026-12-26) were computed with "muscl",
        d["global_hydro_scheme"] = cfg.hydro_scheme                    # whatever their hydro_scheme says
    d["physics_version"] = PHYSICS_VERSION
    return json.dumps(d, default=lambda v: v.item() if hasattr(v, "item") else str(v))


def _norm(key: str, v: Any) -> Any:
    if key == "molecules" and v is not None:
        return sorted(str(m) for m in v)
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, (tuple, list)):
        return [_norm("", x) for x in v]
    return v.item() if hasattr(v, "item") else v


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def _model_keys(cfg, model: str) -> Tuple[str, ...]:
    """The defining parameters that this kind of model uses."""
    keys = _STAR
    if model == "star-in-box":
        keys += _GLOBAL
    else:
        keys += _BOX
        if cfg.rt_geometry == "spherical":
            keys += ("n_tangent",)
        if cfg.bottom_boundary == "closed":
            keys += _BOX_CLOSED
    if cfg.rt_ray_sampling == "lookup":
        keys += ("rt_substeps",)
    return keys


def _show(key: str, v: Any) -> str:
    return ", ".join(v) if key == "molecules" and v is not None else repr(v)


def _compare_params(cfg, stored: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """(differences that forbid continuing, notes) of the current parameters against those stored in a snapshot."""
    model = str(stored.get("model", ""))
    diff, notes, unknown = [], [], []
    if model == "star-in-box":
        stored = {**stored, "hydro_scheme": stored.get("global_hydro_scheme", "muscl")}
    now_type, old_type = cfg.model_type, stored.get("model_type")
    if now_type != old_type and now_type != model:
        diff.append(f"model_type: now {now_type!r}, snapshot {old_type!r} ({model})")
    for k in _model_keys(cfg, model) + _MAY_CHANGE:
        if k not in stored:
            unknown.append(k)
            continue
        a, b = _norm(k, getattr(cfg, k)), _norm(k, stored[k])
        if not _same(a, b):
            line = f"{k}: now {_show(k, a)}, snapshot {_show(k, b)}"
            (notes if k in _MAY_CHANGE else diff).append(line)
    if notes:
        notes = ["Changed since the snapshot (allowed): " + "; ".join(notes)]
    if stored.get("physics_version") != PHYSICS_VERSION:
        notes.append(f"WARNING: the snapshot was made with SPHERA physics version {stored.get('physics_version', 'before 2026-12-25')}"
                     f", now {PHYSICS_VERSION}: opacities and other physics changed. The run adjusts to them first; only averages "
                     "over later times belong to the new version")
    if unknown:
        notes.append("Not stored in the snapshot, so not checked: " + ", ".join(unknown))
    return diff, notes


def _log_header(log_path: str, run_name: str) -> str:
    """The lines of run.log from the start of its last session on ('' if there are none)."""
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            lines = [ln for ln in fh if not ln.startswith("[3D] step")]
    except OSError:
        return ""
    start = [i for i, ln in enumerate(lines) if re.match(r"\[3D\] .*: Teff=[\d.]+ K, log g=", ln)]
    return "".join(lines[start[-1]:]) if start else ""


def _compare_log(cfg, sn, log_path: str) -> Tuple[List[str], List[str]]:
    """As _compare_params for a snapshot without stored parameters: grid of the snapshot and start lines of run.log."""
    model = "star-in-box" if "x_R1" in sn.files else "box-in-star"
    diff: List[str] = []
    if cfg.model_type not in ("auto", model):
        diff.append(f"model_type: now {cfg.model_type!r}, snapshot {model!r}")
    log = _log_header(log_path, cfg.run_name)
    if not log:
        return diff + ["the snapshot has no stored parameters and run.log has none either: they cannot be checked"], []
    done = set()

    def check(name: str, now: Any, pattern: str, conv=float, tol: float = 0.0, absent: Any = None) -> None:
        m = re.search(pattern, log)
        old = conv(m.group(1)) if m else absent
        if old is None:
            return
        done.add(name)
        if (abs(now - old) > tol) if conv is float else (now != old):
            diff.append(f"{name}: now {now!r}, run.log {old!r}")

    check("teff", float(cfg.teff), r": Teff=([\d.]+) K", tol=0.51)
    check("logg", float(cfg.logg), r"log g=([-+\d.]+)", tol=0.0051)
    check("m_h", float(cfg.m_h), r"\[M/H\]=([-+\d.]+);", tol=0.0051)
    check("nx x ny x nz", f"{cfg.nx}x{cfg.ny}x{cfg.nz}", r"; grid (\d+x\d+x\d+);", str)
    done.update(("nx", "ny", "nz"))
    check("solar_abundances", cfg.solar_abundances, r"Solar reference abundances: .*\('(\w+)'\)", str)
    check("number of opacity bins", len(cfg.bin_edges) + 1, r"\[3D\] (\d+) opacity bins", int)
    check("rt_ray_sampling", cfg.rt_ray_sampling, r"rt_ray_sampling = '(\w+)'", str, absent="linear")
    if cfg.rt_ray_sampling == "lookup":
        check("rt_substeps", int(cfg.rt_substeps), r"up to (\d+) sub-steps", int)
    if model == "star-in-box":
        check("hydro_scheme", cfg.hydro_scheme, r"\(hydro_scheme = '(\w+)'\)", str, absent="muscl")
        check("global_n_rays", int(cfg.global_n_rays), r"long characteristics along (\d+) directions", int)
        check("core_radius", float(cfg.core_radius), r"core radius ([\d.]+) R1", tol=0.0006)
        check("global_box_half_width", float(cfg.global_box_half_width) * 2, r"cells, side ([\d.]+) R1", tol=0.006)
    else:
        from sphera.convection_hse import resolve_alpha_mlt
        check("rt_geometry", cfg.rt_geometry, r"\[3D\] (Plane-parallel|Spherical) radiative transfer",
              lambda s: s.lower())
        check("n_mu", int(cfg.n_mu), r"radiative transfer.*: (\d+) (?:core|inclinations)", int)
        check("n_phi", int(cfg.n_phi), r" x (\d+) azimuths", int)
        check("hydro_scheme", cfg.hydro_scheme, r"\(hydro_scheme = '(\w+)'\)", str)
        check("alpha_mlt", round(float(resolve_alpha_mlt(cfg.alpha_mlt, cfg.teff, cfg.logg, cfg.m_h)[0]), 3),
              r"1D reference model: mixing length alpha = ([\d.]+)", tol=0.0006)
        m = re.search(r"Bottom entropy set: s_bottom = ([\d.e+]+)", log)
        if m or "[3D] Bottom entropy: " in log:
            done.add("s_bottom")
            old = float(m.group(1)) if m else None
            now = None if cfg.s_bottom is None else float(cfg.s_bottom)
            if (now is None) != (old is None) or (old is not None and abs(now / old - 1.0) > 1e-5):
                diff.append(f"s_bottom: now {now!r}, run.log {old!r}")
    unchecked = [k for k in _model_keys(cfg, model) if k not in done
                 and not (k == "bin_edges" and "number of opacity bins" in done)]
    return diff, ["The snapshot is from before parameters were stored (2026-12-22): compared with run.log and the grid; "
                  "make sure yourself that these are unchanged: " + ", ".join(unchecked)]


def find_continuation(cfg) -> Tuple[Optional[str], List[str]]:
    """(last snapshot of the run folder, messages to print) for continue_run = True; (None, messages) if the folder has
    no snapshot, i.e. a fresh run. Raises ValueError if the snapshot belongs to other parameters: a fresh run would
    delete it."""
    snap_dir = os.path.join(cfg.out_dir, "snapshots")
    num = lambda f: int(re.search(r"snap_(\d+)s\.npz$", f).group(1))  # noqa: E731
    files = [f for f in glob.glob(os.path.join(glob.escape(snap_dir), "snap_*.npz")) if re.search(r"snap_\d+s\.npz$", f)]
    files.sort(key=num, reverse=True)                                 # latest stellar time first
    msgs: List[str] = []
    broken: List[str] = []
    for f in files:
        try:
            with np.load(f, allow_pickle=False) as sn:
                float(sn["t"])
                if "params" in sn.files:
                    diff, notes = _compare_params(cfg, json.loads(str(sn["params"])))
                else:
                    diff, notes = _compare_log(cfg, sn, os.path.join(cfg.out_dir, "run.log"))
        except (EOFError, KeyError, ValueError, zipfile.BadZipFile) as exc:
            broken.append(f)
            msgs.append(f"WARNING: {f} is damaged ({type(exc).__name__}, e.g. the run was stopped while writing it): renamed to "
                        "*.damaged, using the one before it")
            continue
        if diff:
            raise ValueError(
                f"continue_run = True, but the last snapshot of '{cfg.run_name}' belongs to other parameters:\n  "
                + "\n  ".join(diff) + f"\n({f})\nNothing was changed or deleted. Set the parameters back to continue that "
                "run, choose another run_name for a new one, or set continue_run = False to delete the old run and start "
                "afresh. (run_3d(cfg, restart_from=<snapshot>) continues it with the changed parameters.)")
        for b in broken:                                   # else the averages at the end of the run would stumble over it
            os.replace(b, b + ".damaged")
        return f, msgs + [f"continue_run = True: continuing the run from its last snapshot {os.path.basename(f)}"] + notes
    if files:
        raise ValueError(f"continue_run = True, but none of the {len(files)} snapshot(s) in {snap_dir} is readable. Nothing "
                         "was changed or deleted; set continue_run = False to delete them and start afresh.")
    return None, [f"continue_run = True, but '{cfg.run_name}' has no snapshot yet: starting a fresh run"]


def check_grid(sn, z, x) -> Optional[str]:
    """None if the snapshot's box-in-a-star grid is the current one, else a description of the difference."""
    zs, xs = np.asarray(sn["z"]), np.asarray(sn["x"])
    if zs.shape != np.shape(z) or xs.shape != np.shape(x):
        return f"{xs.size} x {zs.size} cells (x, z) in the snapshot, {np.size(x)} x {np.size(z)} now"
    d = max(float(np.max(np.abs(zs - z)) / np.ptp(z)), float(np.max(np.abs(xs - x)) / np.ptp(x)))
    return f"cell positions differ by up to {100 * d:.2g}% of the box size" if d > 1.0e-6 else None


def save_snapshot(path: str, **arrays: Any) -> None:
    """np.savez through a temporary file, so a run stopped while writing leaves no half-written snapshot."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)
