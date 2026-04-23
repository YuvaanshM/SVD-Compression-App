from __future__ import annotations

import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from matplotlib import patches
from matplotlib import pyplot as plt
from matplotlib.widgets import Button, Slider
from PIL import Image

Image.MAX_IMAGE_PIXELS = 200_000_000

import svd

PACKAGE_DIR = Path(__file__).resolve().parent
USER_DEFAULT_IMAGE = PACKAGE_DIR / "user_default.png"

_MAX_INPUT_SIDE = 512
_ALLOWED_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def _is_allowed_image_path(path: str) -> bool:
    return Path(path).suffix.lower() in _ALLOWED_IMAGE_EXTENSIONS


# ── file dialogs (subprocess only — no tkinter on macOS) ─────────────────────

def _osascript(script: str) -> str:
    try:
        r = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=300,
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _ask_open_tkinter() -> str:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    root.update()
    path = filedialog.askopenfilename(
        parent=root,
        title="Choose an image",
        filetypes=[
            ("Images", "*.png *.jpg *.jpeg *.gif *.bmp *.tif *.tiff *.webp"),
        ],
    )
    root.destroy()
    return path or ""


def _ask_save_tkinter() -> str:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    root.update()
    path = filedialog.asksaveasfilename(
        parent=root,
        defaultextension=".png",
        filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("All files", "*.*")],
    )
    root.destroy()
    return path or ""


def ask_open_image() -> str:
    path = ""
    if sys.platform == "darwin":
        path = _osascript(
            "try\n"
            "  set f to choose file of type {\"public.image\"} with prompt \"Choose an image\"\n"
            "  return POSIX path of f\n"
            "on error\n  return \"\"\nend try"
        )
    else:
        path = _ask_open_tkinter()
    if not path or not _is_allowed_image_path(path):
        return ""
    return path


def ask_save_image() -> str:
    if sys.platform == "darwin":
        return _osascript(
            "try\n"
            "  set f to choose file name with prompt \"Save compressed image\" "
            "default name \"compressed.png\"\n"
            "  return POSIX path of f\n"
            "on error\n  return \"\"\nend try"
        )
    return _ask_save_tkinter()


# ── image helpers ─────────────────────────────────────────────────────────────

def create_default_image(size: Tuple[int, int] = (256, 384)) -> Image.Image:
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w]
    r = (255 * (xx / max(w - 1, 1))).astype(np.uint8)
    g = (255 * (yy / max(h - 1, 1))).astype(np.uint8)
    b = (255 * np.sin(xx / 40 + yy / 50) * 0.5 + 127).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=2), mode="RGB")


def load_pil_for_startup() -> Image.Image:
    if USER_DEFAULT_IMAGE.is_file():
        return Image.open(USER_DEFAULT_IMAGE).convert("RGB")
    return create_default_image()


def pil_resize_for_memory(pil: Image.Image, max_side: int = _MAX_INPUT_SIDE) -> Image.Image:
    pil = pil.convert("RGB")
    try:
        resample = Image.Resampling.LANCZOS
    except AttributeError:
        resample = Image.LANCZOS  # type: ignore[attr-defined]
    pil.thumbnail((max_side, max_side), resample)
    return pil


def pil_to_array(pil: Image.Image, use_rgb: bool) -> np.ndarray:
    if use_rgb:
        return np.asarray(pil, dtype=np.float64)
    return np.asarray(pil.convert("L"), dtype=np.float64)


def image_to_array_rgb(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.float64)


def image_to_array_gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float64)


def clip_for_display(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0, 255).astype(np.uint8)


# ── main viewer ───────────────────────────────────────────────────────────────
# Threading rule (macOS Cocoa is strict):
#   Background threads → only file I/O, image decode/resize, SVD math, osascript.
#   Main thread only   → everything that touches fig / ax / canvas.
# We bridge via a queue.Queue + a matplotlib timer that drains it on the main thread.

def run_interactive_viewer(A: np.ndarray, use_rgb: bool) -> None:
    rank = svd.max_rank(A)
    state: Dict[str, Any] = {
        "A": A,
        "svd_data": None,
        "is_rgb": use_rgb,
        "k_max": rank,
        "k_span": max(0, rank - 1),
        "busy": False,
    }

    ui_queue: queue.Queue = queue.Queue()

    # ── figure layout ────────────────────────────────────────────────────────
    plt.rcParams.update(
        {
            "figure.facecolor": "#ececf0",
            "axes.edgecolor": "#d0d0d8",
            "axes.labelcolor": "#374151",
            "text.color": "#1f2937",
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    fig.patch.set_facecolor("#ececf0")
    plt.subplots_adjust(bottom=0.30, top=0.90, wspace=0.08)
    ax_orig, ax_cmp = axes
    ax_orig.set_title("Original", fontsize=11, fontweight="500", pad=8)
    ax_cmp.set_title("Compressed preview", fontsize=11, fontweight="500", pad=8)
    fig.suptitle("SVD image compression", fontsize=13, fontweight="600", y=0.98)

    prog_ax = fig.add_axes([0.12, 0.14, 0.50, 0.022])
    prog_ax.set_xlim(0, 1)
    prog_ax.set_ylim(0, 1)
    prog_ax.axis("off")
    prog_bg = patches.Rectangle(
        (0, 0.1), 1, 0.8, facecolor="#d8dce3", edgecolor="none", linewidth=0
    )
    prog_fill = patches.Rectangle(
        (0, 0.1), 0, 0.8, facecolor="#3b82f6", edgecolor="none", linewidth=0
    )
    prog_ax.add_patch(prog_bg)
    prog_ax.add_patch(prog_fill)

    slider_ax = fig.add_axes([0.12, 0.075, 0.50, 0.034])
    slider_ax.set_facecolor("#ececf0")
    upload_ax = fig.add_axes([0.64, 0.078, 0.10, 0.042])
    compress_ax = fig.add_axes([0.75, 0.078, 0.11, 0.042])
    save_ax = fig.add_axes([0.87, 0.078, 0.10, 0.042])
    btn_upload = Button(upload_ax, "Upload", color="#f9fafb", hovercolor="#e5e7eb")
    btn_compress = Button(compress_ax, "Compress", color="#2563eb", hovercolor="#1d4ed8")
    btn_save = Button(save_ax, "Save", color="#f9fafb", hovercolor="#e5e7eb")

    # k = k_max − slider position: left = higher k (less compression), right = lower k (more).
    fig.text(
        0.115,
        0.048,
        "Lower Compression",
        ha="left",
        va="top",
        fontsize=9,
        color="#6b7280",
    )
    fig.text(
        0.615,
        0.048,
        "Higher Compression",
        ha="right",
        va="top",
        fontsize=9,
        color="#6b7280",
    )
    k_readout = fig.text(
        0.37,
        0.115,
        "",
        ha="center",
        va="top",
        fontsize=9,
        color="#374151",
    )

    slider: Optional[Slider] = None  # set in _replace_slider

    # ── main-thread UI helpers (safe to call from timer or button callbacks) ─
    def _set_progress(p: float) -> None:
        prog_fill.set_width(float(np.clip(p, 0, 1)))
        fig.canvas.draw_idle()

    def _status_left(msg: str) -> None:
        ax_orig.clear()
        ax_orig.axis("off")
        ax_orig.set_facecolor("#f0f0f0")
        ax_orig.text(0.5, 0.5, msg, ha="center", va="center",
                     transform=ax_orig.transAxes, fontsize=11,
                     color="#333", multialignment="center")
        fig.canvas.draw_idle()

    def _show_image_left(arr: np.ndarray, is_rgb: bool) -> None:
        ax_orig.clear()
        ax_orig.axis("off")
        data = clip_for_display(arr)
        if is_rgb and data.ndim == 3:
            ax_orig.imshow(data, interpolation="bilinear", aspect="equal")
        else:
            ax_orig.imshow(data, cmap="gray", vmin=0, vmax=255,
                           interpolation="bilinear", aspect="equal")
        fig.canvas.draw_idle()

    def _placeholder_right() -> None:
        ax_cmp.clear()
        ax_cmp.axis("off")
        ax_cmp.set_facecolor("#e4e6eb")
        ax_cmp.text(
            0.5,
            0.5,
            "Adjust the slider, then press Compress",
            ha="center",
            va="center",
            transform=ax_cmp.transAxes,
            fontsize=11,
            color="#4b5563",
        )
        fig.canvas.draw_idle()

    def _show_image_right(arr: np.ndarray, is_rgb: bool) -> None:
        ax_cmp.clear()
        ax_cmp.axis("off")
        data = clip_for_display(arr)
        if is_rgb and data.ndim == 3:
            ax_cmp.imshow(data, interpolation="bilinear", aspect="equal")
        else:
            ax_cmp.imshow(data, cmap="gray", vmin=0, vmax=255,
                          interpolation="bilinear", aspect="equal")
        fig.canvas.draw_idle()

    def _slider_to_k() -> int:
        span = float(max(state["k_span"], 1))
        pos = float(np.clip(state["slider"].val, 0.0, span))
        k = int(round(state["k_max"] - pos))
        return int(np.clip(k, 1, state["k_max"]))

    def _update_k_readout(_val: Optional[float] = None) -> None:
        k = _slider_to_k()
        k_readout.set_text(f"Rank k = {k} (of {state['k_max']})")
        fig.canvas.draw_idle()

    def _replace_slider(k_span: int) -> None:
        nonlocal slider
        slider_ax.clear()
        slider_ax.set_facecolor("#ececf0")
        slider_ax.set_navigate(False)
        span = float(max(k_span, 1))
        slider = Slider(
            slider_ax,
            "",
            0.0,
            span,
            valinit=0.0,
            valstep=None,
            track_color="#dfe3e8",
            handle_style={"facecolor": "#ffffff", "edgecolor": "#6b7280", "size": 9},
            initcolor="none",
        )
        state["slider"] = slider
        slider.on_changed(_update_k_readout)
        _update_k_readout()

    _replace_slider(state["k_span"])

    def _reconstruct(k: int) -> np.ndarray:
        k = int(np.clip(k, 1, state["k_max"]))
        if state["is_rgb"]:
            return svd.reconstruct_rgb(state["svd_data"], k)
        U, S, Vt = state["svd_data"]
        return svd.reconstruct_image(U, S, Vt, k)

    # ── queue dispatcher (runs on main thread via timer) ─────────────────────
    def _drain_queue() -> None:
        try:
            while True:
                msg = ui_queue.get_nowait()
                kind = msg[0]
                if kind == "status":
                    _status_left(msg[1])
                elif kind == "progress":
                    _set_progress(msg[1])
                elif kind == "svd_done":
                    svd_data, is_rgb, new_A, k_max, k_span = msg[1], msg[2], msg[3], msg[4], msg[5]
                    state["svd_data"] = svd_data
                    state["is_rgb"]   = is_rgb
                    state["A"]        = new_A
                    state["k_max"]    = k_max
                    state["k_span"]   = k_span
                    state["busy"]     = False
                    _set_progress(0.0)
                    _replace_slider(k_span)
                    _show_image_left(new_A, is_rgb)
                    _placeholder_right()
                elif kind == "svd_error":
                    state["busy"] = False
                    _set_progress(0.0)
                    _status_left(f"Error:\n{msg[1]}")
                elif kind == "cancel":
                    state["busy"] = False
                    _set_progress(0.0)
                    _show_image_left(state["A"], state["is_rgb"])
                    _placeholder_right()
        except queue.Empty:
            pass

    timer = fig.canvas.new_timer(interval=80)
    timer.add_callback(_drain_queue)
    timer.start()

    # ── background worker: file pick → resize → SVD ──────────────────────────
    def _bg_upload() -> None:
        try:
            path = ask_open_image()            # blocking osascript subprocess
            if not path:
                ui_queue.put(("cancel",))
                return
            if not _is_allowed_image_path(path):
                ui_queue.put(
                    (
                        "svd_error",
                        "Unsupported file type. Please upload: .png, .jpg, .jpeg, .gif, .bmp, .tif, .tiff, or .webp",
                    )
                )
                return

            ui_queue.put(("status", "Loading image…"))
            try:
                pil = Image.open(path)
                pil.load()
            except OSError as err:
                ui_queue.put(("svd_error", str(err)))
                return

            ui_queue.put(("status", "Resizing…"))
            pil = pil_resize_for_memory(pil)
            try:
                pil.save(USER_DEFAULT_IMAGE)
            except OSError:
                pass

            ui_queue.put(("status", "Computing SVD…"))
            new_A  = pil_to_array(pil, use_rgb)
            k_max = svd.max_rank(new_A)
            k_span = max(0, k_max - 1)

            if use_rgb and new_A.ndim == 3 and new_A.shape[2] == 3:
                out = []
                for c in range(3):
                    out.append(svd.compute_svd(new_A[:, :, c]))
                    ui_queue.put(("progress", (c + 1) / 3.0))
                ui_queue.put(("svd_done", out, True, new_A, k_max, k_span))
            else:
                U, S, Vt = svd.compute_svd(new_A)
                ui_queue.put(("progress", 1.0))
                ui_queue.put(("svd_done", (U, S, Vt), False, new_A, k_max, k_span))
        except Exception as exc:
            ui_queue.put(("svd_error", str(exc)))

    def _bg_save(arr: np.ndarray) -> None:
        try:
            path = ask_save_image()
            if path:
                Image.fromarray(clip_for_display(arr)).save(path)
        except Exception:
            pass

    # ── button callbacks (always on main thread) ─────────────────────────────
    def on_upload(_event) -> None:
        if state["busy"]:
            return
        state["busy"] = True
        _status_left("Opening file picker…")
        threading.Thread(target=_bg_upload, daemon=True).start()

    def on_compress(_event) -> None:
        if state["busy"] or state["svd_data"] is None:
            return
        k  = _slider_to_k()
        Ak = _reconstruct(k)
        _show_image_right(Ak, state["is_rgb"])

    def on_save(_event) -> None:
        if not ax_cmp.images or state["svd_data"] is None:
            return
        k  = _slider_to_k()
        Ak = _reconstruct(k)
        threading.Thread(target=_bg_save, args=(Ak,), daemon=True).start()

    btn_upload.on_clicked(on_upload)
    btn_compress.on_clicked(on_compress)
    btn_save.on_clicked(on_save)

    # ── startup SVD ──────────────────────────────────────────────────────────
    def _bg_startup() -> None:
        try:
            if use_rgb and A.ndim == 3 and A.shape[2] == 3:
                out = []
                for c in range(3):
                    out.append(svd.compute_svd(A[:, :, c]))
                    ui_queue.put(("progress", (c + 1) / 3.0))
                k_max = svd.max_rank(A)
                k_span = max(0, k_max - 1)
                ui_queue.put(("svd_done", out, True, A, k_max, k_span))
            else:
                U, S, Vt = svd.compute_svd(A)
                k_max = svd.max_rank(A)
                k_span = max(0, k_max - 1)
                ui_queue.put(("progress", 1.0))
                ui_queue.put(("svd_done", (U, S, Vt), False, A, k_max, k_span))
        except Exception as exc:
            ui_queue.put(("svd_error", str(exc)))

    _status_left("Computing SVD…")
    state["busy"] = True
    threading.Thread(target=_bg_startup, daemon=True).start()

    plt.show()
    timer.stop()
