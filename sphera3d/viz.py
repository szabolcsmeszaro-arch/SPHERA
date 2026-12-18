"""PNG frames of the 3D model's evolution and their assembly into an MP4 video."""

import glob
import os
from collections import deque
from typing import Dict, List, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1.0e8


FONT_SIZE = 12.0       # base text size [pt] of the frames (matplotlib's default is 10)
LEGEND_SIZE = 12.0


def _canvas(width_px: int, height_px: int):
    """Figure of exactly width_px x height_px pixels on a 16 x 9 inch canvas (the dpi scales with the requested size,
    so text and panels keep their proportions at any resolution). Panels are placed at fixed positions (_axes), so
    they do not move from frame to frame when tick labels or numbers change."""
    dpi = min(width_px / 16.0, height_px / 9.0)
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    return fig, dpi


def _axes(fig, left: float, bottom: float, width: float, height: float):
    """Axes at a fixed position given in inches on the 16 x 9 inch canvas."""
    return fig.add_axes([left / 16.0, bottom / 9.0, width / 16.0, height / 9.0])


def _colorbar(fig, im, ax, label=None):
    """Colour bar at a fixed position just right of ax, with the height of ax."""
    x0, y0, w, h = ax.get_position().bounds
    cax = fig.add_axes([x0 + w + 0.1 / 16.0, y0, 0.2 / 16.0, h])
    cb = fig.colorbar(im, cax=cax)
    if label:
        cb.set_label(label)
    return cb


def _title(fig, title, t, t_unit_s, t_unit, teff_now):
    fig.suptitle(f"{title}    t = {t / t_unit_s:.2f} {t_unit}    Teff = {teff_now:.1f} K", fontsize=16,
                 fontweight="bold")


def _time_axis(ax, t_unit):
    ax.set_xlabel(f"time [{t_unit}]")
    ax.grid(alpha=0.3)
    ax.margins(x=0.01)


def _render_frame(path: str, t: float, x_mm: np.ndarray, y_mm: np.ndarray, z_mm: np.ndarray, I_top: np.ndarray,
                 T_xz: np.ndarray, vx_xz: np.ndarray, vz_xz: np.ndarray, vz_surface: np.ndarray, z_surface_mm: float,
                 hist: Dict[str, List[float]], teff_nominal: float, title: str,
                 width_px: int = 1600, height_px: int = 900, t_unit_s: float = 60.0, t_unit: str = "min") -> None:
    """One frame of exactly width_px x height_px pixels: emergent intensity and v_z near the surface (left), the
    vertical T slice with velocities (centre, full height), Teff(t) and velocities(t) (right)."""
    fig, dpi = _canvas(width_px, height_px)
    # fixed panel positions [inch]: maps 2.9 x 2.9 at the left, the slice 4.2 x 7.2 in the centre, plots at the right
    a_I, a_v = _axes(fig, 0.8, 4.9, 2.9, 2.9), _axes(fig, 0.8, 0.6, 2.9, 2.9)
    a_T = _axes(fig, 5.75, 0.6, 4.2, 7.2)
    a_te, a_vel = _axes(fig, 12.0, 4.9, 3.8, 2.9), _axes(fig, 12.0, 0.6, 3.8, 2.9)
    ext_xy = [x_mm[0], x_mm[-1], y_mm[0], y_mm[-1]]

    ax = a_I
    I_rel = I_top / max(float(np.mean(I_top)), 1e-300)
    im = ax.imshow(I_rel.T, origin="lower", extent=ext_xy, cmap="gray", vmin=np.percentile(I_rel, 1),
                   vmax=np.percentile(I_rel, 99))
    ax.set_title(f"Emergent intensity I(mu=1) / <I>\ncontrast {100 * np.std(I_rel):.1f}%")
    ax.set_xlabel("x [Mm]"); ax.set_ylabel("y [Mm]")
    _colorbar(fig, im, ax)

    ax = a_v
    lim = max(float(np.percentile(np.abs(vz_surface), 99)) / 1e5, 0.1)
    im = ax.imshow(vz_surface.T / 1e5, origin="lower", extent=ext_xy, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_title(f"Vertical velocity at z = {z_surface_mm:.2f} Mm\n(red = up)")
    ax.set_xlabel("x [Mm]"); ax.set_ylabel("y [Mm]")
    _colorbar(fig, im, ax, "v_z [km/s]")

    ax = a_T
    im = ax.imshow(T_xz, origin="lower", aspect="auto", extent=[x_mm[0], x_mm[-1], z_mm[0], z_mm[-1]], cmap="inferno")
    step_x = max(1, len(x_mm) // 16)
    step_z = max(1, len(z_mm) // 16)
    ax.quiver(x_mm[::step_x], z_mm[::step_z], vx_xz[::step_z, ::step_x] / 1e5, vz_xz[::step_z, ::step_x] / 1e5,
              color="cyan", scale=60, width=0.003)
    ax.axhline(z_surface_mm, color="w", lw=0.8, ls="--")
    ax.set_title("Temperature and velocity, vertical slice y = 0\n(dashed: surface layer of the v_z map)")
    ax.set_xlabel("x [Mm]"); ax.set_ylabel("height z [Mm]  (0 = tau_Ross = 1 of the 1D model)")
    _colorbar(fig, im, ax, "T [K]")

    tt = np.asarray(hist["t"]) / t_unit_s
    ax = a_te
    ax.plot(tt, hist["teff"], color="C3", lw=1.3, label="Teff (emergent flux)")
    ax.axhline(teff_nominal, color="0.4", ls="--", lw=1, label=f"1D nominal {teff_nominal:.0f} K")
    ax.set_ylabel("Teff [K]"); ax.set_title("Effective temperature")
    _time_axis(ax, t_unit)
    ax.legend(fontsize=LEGEND_SIZE, loc="best", framealpha=0.85)

    ax = a_vel
    ax.plot(tt, np.asarray(hist["vrms"]) / 1e5, color="C0", lw=1.3, label="v_rms (whole box)")
    ax.plot(tt, np.asarray(hist["vz_rms_surf"]) / 1e5, color="C2", lw=1.3, label="v_z rms at z = 0")
    ax.set_ylabel("velocity [km/s]"); ax.set_title("Velocities")
    _time_axis(ax, t_unit)
    ax.legend(fontsize=LEGEND_SIZE, loc="best", framealpha=0.85)

    _title(fig, title, t, t_unit_s, t_unit, float(hist["teff"][-1]) if len(hist["teff"]) else float("nan"))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _render_frame_global(path: str, t: float, c_r1: np.ndarray, I_z: np.ndarray, T_xz: np.ndarray,
                        vx_xz: np.ndarray, vz_xz: np.ndarray, vr_xz: np.ndarray, hist: Dict[str, List[float]],
                        teff_nominal: float, title: str, width_px: int = 1600, height_px: int = 900,
                        t_unit_s: float = 86400.0, t_unit: str = "d") -> None:
    """Frame of the star-in-a-box model, same arrangement as the box-in-star frame: left the star seen along z
    (emergent intensity) and the radial velocity in the slice y = 0; centre (full height) T and velocity in that
    slice; right Teff(t), and L/L_1D and R/R1 versus time. The centre column is as wide as the square map is
    tall. c_r1: cell-centre coordinates in units of R1; slices are indexed [x, z]."""
    fig, dpi = _canvas(width_px, height_px)
    # fixed panel positions [inch]: maps 2.9 x 2.9 at the left, the slice 4.8 x 4.8 in the centre, plots at the right
    a_I, a_v = _axes(fig, 0.8, 4.9, 2.9, 2.9), _axes(fig, 0.8, 0.6, 2.9, 2.9)
    a_T = _axes(fig, 5.75, 1.8, 4.8, 4.8)
    a_te, a_L = _axes(fig, 12.6, 4.95, 3.2, 2.6), _axes(fig, 12.6, 0.6, 3.2, 2.7)
    top = fig
    h = 0.5 * (c_r1[1] - c_r1[0])
    ext = [c_r1[0] - h, c_r1[-1] + h, c_r1[0] - h, c_r1[-1] + h]
    circ = lambda ax: ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="c", lw=0.8, ls="--"))

    ax = a_I
    I_rel = I_z / max(float(np.max(I_z)), 1e-300)
    im = ax.imshow(I_rel.T, origin="lower", extent=ext, cmap="afmhot", vmin=0.0, vmax=1.0)
    circ(ax)
    ax.set_title("Emergent intensity, seen along z")
    ax.set_xlabel("x [R1]"); ax.set_ylabel("y [R1]")
    _colorbar(top, im, ax, "I / I_max")

    ax = a_T
    im = ax.imshow(np.log10(T_xz).T, origin="lower", extent=ext, cmap="inferno")
    st = max(1, len(c_r1) // 20)
    ax.quiver(c_r1[::st], c_r1[::st], vx_xz[::st, ::st].T / 1e5, vz_xz[::st, ::st].T / 1e5, color="cyan",
              scale=40 * max(float(np.percentile(np.hypot(vx_xz, vz_xz), 95)) / 1e5, 1.0), width=0.003)
    circ(ax)
    ax.set_title("Temperature and velocity, slice y = 0\n(dashed: R1 of the 1D model)")
    ax.set_xlabel("x [R1]"); ax.set_ylabel("z [R1]")
    _colorbar(top, im, ax, "log10 T [K]")

    ax = a_v
    lim = max(float(np.percentile(np.abs(vr_xz), 99)) / 1e5, 0.1)
    im = ax.imshow(vr_xz.T / 1e5, origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
    circ(ax)
    ax.set_title("Radial velocity, slice y = 0\n(red = outward)")
    ax.set_xlabel("x [R1]"); ax.set_ylabel("z [R1]")
    _colorbar(top, im, ax, "v_r [km/s]")

    tt = np.asarray(hist["t"]) / t_unit_s
    # legends above the plots (they replace the panel titles), so they never cover the curves
    leg = dict(fontsize=LEGEND_SIZE, loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.1), ncol=2, mode="expand",
               borderaxespad=0.0, frameon=False, handlelength=1.5)
    ax = a_te
    ax.plot(tt, hist["teff"], color="C3", lw=1.3, label="Teff (R*)")
    if "teff_c" in hist:
        ax.plot(tt, hist["teff_c"], color="C4", lw=1.1, label="Teff_c (R_c)")
    ax.axhline(teff_nominal, color="0.4", ls="--", lw=1, label=f"1D: {teff_nominal:.0f} K")
    ax.set_ylabel("Teff [K]")
    _time_axis(ax, t_unit)
    ax.legend(**leg)

    ax = a_L
    ax.plot(tt, hist["L_ratio"], color="C1", lw=1.3, label="L / L_1D")
    if "Lcore_ratio" in hist:
        ax.plot(tt, hist["Lcore_ratio"], color="C2", lw=0.8, alpha=0.7, label="L_core / L_1D")
    ax.plot(tt, hist["R_ratio"], color="C0", lw=1.3, label="R* / R1")
    if "Rc_ratio" in hist:
        ax.plot(tt, hist["Rc_ratio"], color="C4", lw=1.1, label="R_c / R1")
    ax.axhline(1.0, color="0.4", ls="--", lw=1)
    ax.set_ylabel("L / L_1D,  R / R1")
    _time_axis(ax, t_unit)
    ax.legend(**leg)

    _title(fig, title, t, t_unit_s, t_unit, float(hist["teff"][-1]) if len(hist["teff"]) else float("nan"))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def render_frame(*args, **kwargs) -> None:
    """Box-in-a-star frame (_render_frame) with the frame's base text size (FONT_SIZE)."""
    with plt.rc_context({"font.size": FONT_SIZE}):
        _render_frame(*args, **kwargs)


def render_frame_global(*args, **kwargs) -> None:
    """Star-in-a-box frame (_render_frame_global) with the frame's base text size (FONT_SIZE)."""
    with plt.rc_context({"font.size": FONT_SIZE}):
        _render_frame_global(*args, **kwargs)


class FrameWriter:
    """Draws PNG frames in background worker processes so that the simulation does not wait for matplotlib.

    ``workers`` = number of processes (0 = draw in the calling process). At most 4 frames per worker are queued;
    if drawing falls further behind, ``submit`` waits for the oldest frame (bounded memory). If a worker fails,
    that frame is redrawn in the calling process and all later frames are drawn there too.
    Frame data are plain NumPy arrays (copied at submission), so the workers never touch the GPU.
    """

    def __init__(self, workers: int = 2, render=None):
        self.render = render_frame if render is None else render   # top-level function (picklable)
        self.workers = max(int(workers), 0)
        self._pool = None
        self._pending = deque()
        if self.workers > 0:
            try:
                import multiprocessing as mp
                from concurrent.futures import ProcessPoolExecutor

                self._pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"))
            except Exception as exc:  # e.g. no multiprocessing support in this environment
                print(f"[3D] Background frame drawing unavailable ({exc}); drawing frames in the main process")
                self._pool = None

    @property
    def background(self) -> bool:
        return self._pool is not None

    def submit(self, path: str, *args, **kwargs) -> None:
        if self._pool is None:
            self.render(path, *args, **kwargs)
            return
        while len(self._pending) >= 4 * self.workers:
            self._collect_oldest()
            if self._pool is None:
                self.render(path, *args, **kwargs)
                return
        try:
            fut = self._pool.submit(self.render, path, *args, **kwargs)
        except Exception as exc:  # pool broken (e.g. a worker could not start)
            print(f"[3D] Background frame drawing stopped ({exc!r}); drawing frames in the main process")
            self._fallback()
            self.render(path, *args, **kwargs)
            return
        self._pending.append((fut, path, args, kwargs))

    def _collect_oldest(self) -> None:
        fut, path, args, kwargs = self._pending.popleft()
        try:
            fut.result()
        except Exception as exc:
            print(f"[3D] Background drawing of {os.path.basename(path)} failed ({exc!r}); "
                  "drawing this and all later frames in the main process")
            self._fallback()
            self.render(path, *args, **kwargs)

    def _fallback(self) -> None:
        """Stop the pool; draw every still-queued frame in the calling process."""
        pool, self._pool = self._pool, None
        queued = list(self._pending)
        self._pending.clear()
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        for fut, path, args, kwargs in queued:
            ok = False
            if fut.done() and not fut.cancelled():
                try:
                    fut.result()
                    ok = True
                except Exception:
                    ok = False
            if not ok:
                self.render(path, *args, **kwargs)

    def close(self, wait: bool = True) -> None:
        """Wait for all queued frames (wait=True) or drop them (wait=False, e.g. after an error)."""
        if self._pool is None:
            return
        try:
            if wait:
                while self._pending and self._pool is not None:
                    self._collect_oldest()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=wait, cancel_futures=not wait)
                self._pool = None
            self._pending.clear()


def make_video(png_dir: str, mp4_path: str, fps: int = 12, crf: int = 20) -> str:
    """Assemble frame_*.png in png_dir into an H.264 MP4 at the frames' own size (ffmpeg from imageio-ffmpeg).

    crf: H.264 constant rate factor (0 lossless ... 51 worst; 18 ~ visually lossless, 23 = ffmpeg default).
    Frames whose size differs from the first one (e.g. after a restart with another frame size) are skipped.
    """
    import imageio.v2 as imageio

    frames = sorted(glob.glob(os.path.join(png_dir, "frame_*.png")))
    if not frames:
        return ""
    first = imageio.imread(frames[0])
    h, w0 = first.shape[:2]
    if h % 2 or w0 % 2:
        raise ValueError(f"frame size {w0}x{h} must be even for H.264")
    tmp = mp4_path + ".tmp.mp4"
    skipped = 0
    with imageio.get_writer(tmp, fps=int(fps), codec="libx264", quality=None, pixelformat="yuv420p",
                            macro_block_size=1, ffmpeg_params=["-crf", str(int(crf)), "-preset", "medium"]) as w:
        for f in frames:
            img = imageio.imread(f)
            if img.shape[:2] != (h, w0):
                skipped += 1
                continue
            w.append_data(img[:, :, :3])
    if skipped:
        print(f"[3D] make_video: skipped {skipped} frame(s) whose size differs from {w0}x{h}")
    os.replace(tmp, mp4_path)
    return mp4_path
