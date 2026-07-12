"""
P3 - Solar Radio Burst | Local Prototype
========================================
Opens an e-CALLISTO FITS spectrogram, subtracts the background (revealing the
burst), and saves a PNG. A quick way to confirm the pipeline works before
training.

Usage:
    python3 src/prototype_local.py [path_to_fits]

Dependencies: astropy, numpy, matplotlib
"""
import sys
import os
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")  # render to PNG in a headless environment
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DEFAULT_FITS = os.path.join(PROJ, "data", "sample_Australia-ASSA_20240514_020000.fit.gz")


def read_callisto(path):
    """e-CALLISTO FITS -> (spectrogram 2D, frequencies MHz, time s, header)."""
    with fits.open(path) as hdul:
        data = hdul[0].data.astype(np.float32)   # (frequency, time)
        h = hdul[0].header
        # The binary-table extension holds the TIME and FREQUENCY axis arrays
        try:
            axes = hdul[1].data
            time = np.asarray(axes["TIME"][0], dtype=np.float32).ravel()
            freq = np.asarray(axes["FREQUENCY"][0], dtype=np.float32).ravel()
        except Exception:
            time = np.arange(data.shape[1], dtype=np.float32) * float(h.get("CDELT1", 1))
            freq = np.arange(data.shape[0], dtype=np.float32)
    return data, freq, time, h


def subtract_background(data):
    """Subtract the per-channel time-median -> removes the receiver response, burst pops."""
    bg = np.median(data, axis=1, keepdims=True)
    clean = data - bg
    # outlier clip + [0,1] normalisation
    lo, hi = np.percentile(clean, [2, 98])
    clean = np.clip(clean, lo, hi)
    clean = (clean - lo) / (hi - lo + 1e-9)
    return clean


def plot(raw, clean, freq, time, h, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    extent = [time.min(), time.max(), freq.min(), freq.max()]
    for ax, img, title in [(axes[0], raw, "Raw spectrogram"),
                           (axes[1], clean, "Background-subtracted (burst visible)")]:
        ax.imshow(img, aspect="auto", origin="lower", extent=extent, cmap="viridis")
        ax.set_xlabel("Time (s from file start)")
        ax.set_ylabel("Frequency (MHz)")
        ax.set_title(title)
    fig.suptitle(f"{h.get('INSTRUME','?')}  |  {h.get('DATE-OBS','?')} {h.get('TIME-OBS','?')}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"[OK] PNG saved: {out}")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FITS
    if not os.path.exists(path):
        print(f"[ERROR] FITS not found: {path}")
        sys.exit(1)
    print(f"[..] Reading: {path}")
    data, freq, time, h = read_callisto(path)
    print(f"     shape={data.shape}  frequency={freq.min():.0f}-{freq.max():.0f} MHz  "
          f"duration={time.max()-time.min():.0f} s")
    clean = subtract_background(data)
    out = os.path.join(PROJ, "data", "sample_spectrogram.png")
    plot(data, clean, freq, time, h, out)
    # a simple "activity" measure: mean brightness after background subtraction
    activity = float(clean.mean())
    print(f"     mean activity score = {activity:.3f} (higher = more radio activity)")


if __name__ == "__main__":
    main()
