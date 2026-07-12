"""
P5 - Detecting single-transit (monotransit) events of long-period planets in
TESS light curves with a 1-D CNN trained by synthetic transit injection.
================================================================================
Local, self-contained pipeline (Apple M2 / PyTorch MPS). No Colab required.

Scientific motivation
---------------------
The Box-Least-Squares (BLS) transit search assumes strict periodicity and needs
at least two transits to phase-fold. A planet whose orbital period exceeds the
~27-day TESS sector baseline transits only once and is therefore skipped by
periodic pipelines. Such single-transit ("monotransit") events are exactly where
by-eye searches (Planet Hunters TESS) find many long-period planet candidates,
and they are under-served on the machine-learning side.

Method
------
1. Backgrounds: download a bounded sample of real, photometrically quiet TESS
   two-minute SPOC light curves via lightkurve. Remove NaNs, normalise
   (median-divide), flatten (remove stellar/instrumental variability while
   preserving transit-length dips), and slice into fixed-length windows.
2. Synthetic injection: use batman (Mandel & Agol 2002 analytic model) to
   generate single-transit signals with randomised parameters (radius ratio,
   impact parameter, orbital period -> duration, epoch, limb darkening) and
   inject them into real quiet windows to build POSITIVE examples. Un-injected
   quiet windows plus realistic artefacts (edge ramps, single outliers) are
   NEGATIVES. This yields an unlimited, perfectly labelled training set.
3. Train a 1-D CNN (contains-single-transit vs not).
4. Evaluate on a held-out synthetic test set (ROC-AUC) and, crucially, run an
   INJECTION-RECOVERY analysis: completeness as a function of transit depth and
   of single-event signal-to-noise ratio (SNR).
5. Optionally scan a handful of real, held-out light curves for candidate
   single-transit windows (clearly labelled as candidates requiring vetting).

The transits are SYNTHETIC; the stellar background is REAL. This is stated
explicitly throughout. No results are fabricated.

Usage:  python3 src/monotransit_local.py
Output: data/windows.npz (cache), models/monotransit_cnn.pt,
        outputs/injection_example.png, outputs/recovery_curve.png,
        outputs/roc.png, outputs/candidates.csv, outputs/run_summary.json
"""

import os
import re
import json
import time
import math
import random
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import batman
import lightkurve as lk
from astropy import units as u

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

# ------------------------------- Settings ----------------------------------
SEED = 0

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DATA = os.path.join(PROJ, "data")
OUT = os.path.join(PROJ, "outputs")
MODELS = os.path.join(PROJ, "models")
CACHE = os.path.join(DATA, "mast_cache")
for d in (DATA, OUT, MODELS, CACHE):
    os.makedirs(d, exist_ok=True)

# Background target list: bright, photometrically quiet dwarfs with SPOC 2-min
# data, no strong known transiting planets. Backgrounds are ASSUMED transit-free.
TARGETS = [
    "tau Cet", "HD 219134", "HD 20794", "HD 85512", "HD 40307",
    "HD 69830", "HD 26965", "HD 191408", "HD 32147", "HD 1461",
    "HD 189567", "HD 4308", "HD 102365", "HD 115617", "HD 136352",
    "HD 38858", "HD 10360", "HD 146233",
]
SECTORS_PER_STAR = 2          # cap sectors per star to keep downloads bounded
MAX_SECTORS = 32              # global cap on number of light curves
DL_WORKERS = 6                # parallel MAST downloads

# Windowing
WINDOW_DAYS = 2.0             # window length in days (holds one long-P transit)
L = 512                       # resampled window length (fixed CNN input length)
STRIDE_DAYS = 2.0             # non-overlapping windows for independent examples
MIN_COVERAGE = 0.65           # min fraction of the window covered by real cadences
MAX_WIN_STD = 3.0e-3          # reject windows noisier/more variable than this

# Synthetic transit parameter ranges. rp is sampled LOG-uniformly so the
# low-SNR / shallow / grazing regime near the single-event detection threshold
# is well populated; for bright quiet stars deep giant-planet transits are
# trivially recovered, so the interesting completeness transition lies at small
# radius ratio and high impact parameter.
RP_RANGE = (0.010, 0.11)      # planet-to-star radius ratio (depth = rp^2)
P_RANGE = (20.0, 120.0)       # orbital period (days); long-period -> single transit
B_RANGE = (0.0, 0.95)         # impact parameter (includes grazing geometries)
RHO_RANGE = (0.5, 3.0)        # stellar mean density (g/cm^3), sets duration
LD_U = (0.35, 0.22)           # nominal quadratic limb-darkening (TESS band)
T0_HALF = 0.6                 # epoch sampled in [-T0_HALF, +T0_HALF] days
MAX_T14_FRAC = 0.6            # reject transits longer than this fraction of window

# Dataset sizes
N_POS_TRAIN = 3000
N_NEG_TRAIN = 3000
N_POS_TEST = 2500
N_NEG_TEST = 1500

# CNN training
EPOCHS = 30
BATCH = 128
LR = 1.0e-3
TEST_STAR_FRACTION = 0.25     # fraction of stars held out for the test pool

# Scan
SCAN_STRIDE_DAYS = 0.5
TARGET_FPR = 0.01             # operating-point false-positive rate on negatives

G_CGS = 6.674e-8             # gravitational constant, cgs
# ---------------------------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    # Under threaded lightkurve/astroquery downloads the redirected stdout can be
    # closed; never let logging crash the run (figures are written to files anyway).
    try:
        print(line, flush=True)
    except (ValueError, OSError):
        try:
            import sys
            sys.stderr.write(line + "\n")
        except Exception:
            pass


# ------------------------- 1. Background acquisition ------------------------
def _download_one(product):
    """Download a single SPOC light-curve product; return (name, sector, lc)."""
    try:
        lc = product.download(download_dir=CACHE, flux_column="pdcsap_flux",
                              quality_bitmask="default")
        name = str(product.table["target_name"][0])
        mission = str(product.table["mission"][0])
        m = re.search(r"Sector\s*(\d+)", mission)
        sector = int(m.group(1)) if m else -1
        return (name, sector, lc)
    except Exception as e:
        return (None, None, None)


def acquire_backgrounds():
    """Search and download a bounded set of quiet TESS light curves in parallel."""
    log("Searching MAST for background light curves ...")
    products = []
    seen = set()
    for name in TARGETS:
        if len(products) >= MAX_SECTORS:
            break
        try:
            sr = lk.search_lightcurve(name, author="SPOC", cadence=120)
        except Exception:
            continue
        if sr is None or len(sr) == 0:
            continue
        taken = 0
        for i in range(len(sr)):
            if taken >= SECTORS_PER_STAR or len(products) >= MAX_SECTORS:
                break
            mission = str(sr.table["mission"][i])
            key = (name, mission)
            if key in seen:
                continue
            seen.add(key)
            products.append((name, sr[i]))
            taken += 1
    log(f"Selected {len(products)} light-curve products from {len(TARGETS)} stars; downloading ...")

    results = []
    with ThreadPoolExecutor(max_workers=DL_WORKERS) as ex:
        futs = {ex.submit(_download_one, prod): star for star, prod in products}
        for fut in as_completed(futs):
            name, sector, lc = fut.result()
            if lc is None:
                continue
            results.append((name, sector, lc))
    log(f"Downloaded {len(results)} light curves.")
    return results


def process_lightcurve(name, sector, lc):
    """Clean, normalise and flatten a light curve. Return (t_days, flat_flux)."""
    lc = lc.remove_nans()
    if len(lc.flux) < 2000:
        return None
    lc = lc.normalize()                       # median-divide -> flux ~ 1
    # Flatten with a wide Savitzky-Golay window: removes stellar/instrumental
    # variability but preserves transit-length (hours) dips.
    flat = lc.flatten(window_length=1001, polyorder=2, niters=3, sigma=4)
    t = np.asarray(flat.time.value, dtype=np.float64)
    f = np.asarray(flat.flux.value, dtype=np.float64)
    good = np.isfinite(t) & np.isfinite(f)
    t, f = t[good], f[good]
    if len(t) < 2000:
        return None
    return t, f


def robust_std(x):
    """MAD-based robust standard deviation (insensitive to a short transit)."""
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 1.4826 * mad + 1e-12


def make_windows(processed):
    """Slice each light curve into fixed-length, quality-filtered windows.

    Returns a list of dicts with resampled clean flux and metadata.
    """
    windows = []
    dt_cad = WINDOW_DAYS / L
    for name, sector, (t, f) in processed:
        t0_lc = t[0]
        t_end = t[-1]
        start = t0_lc
        while start + WINDOW_DAYS <= t_end + 1e-9:
            m = (t >= start) & (t < start + WINDOW_DAYS)
            tt, ff = t[m], f[m]
            # Coverage: expected ~ WINDOW_DAYS / cadence(2 min) real cadences
            expected = WINDOW_DAYS / (2.0 / 1440.0)
            coverage = len(tt) / expected
            if coverage >= MIN_COVERAGE and len(tt) >= 50:
                grid = start + (np.arange(L) + 0.5) * dt_cad
                fr = np.interp(grid, tt, ff)
                sig = robust_std(fr)
                # Reject windows that are too variable/noisy or have a strong
                # pre-existing dip (protects background purity).
                depth_excursion = np.median(fr) - np.min(fr)
                if sig <= MAX_WIN_STD and depth_excursion < 8.0 * sig:
                    windows.append(dict(
                        star=name, sector=int(sector), t_start=float(start),
                        flux=fr.astype(np.float32), sigma=float(sig),
                    ))
            start += STRIDE_DAYS
    return windows


# --------------------------- 2. Synthetic injection ------------------------
_TGRID = (-WINDOW_DAYS / 2.0) + (np.arange(L) + 0.5) * (WINDOW_DAYS / L)  # days, centred


def a_over_rs(period_days, rho_cgs):
    """Scaled semi-major axis from period and stellar mean density."""
    P_s = period_days * 86400.0
    return (G_CGS * rho_cgs * P_s ** 2 / (3.0 * math.pi)) ** (1.0 / 3.0)


def transit_duration_days(period, aRs, rp, b, inc_rad):
    """Total (first-to-fourth contact) transit duration T14 (days)."""
    arg = (1.0 / aRs) * math.sqrt(max((1.0 + rp) ** 2 - b ** 2, 0.0)) / math.sin(inc_rad)
    arg = min(max(arg, -1.0), 1.0)
    return (period / math.pi) * math.asin(arg)


def sample_transit_params(rng):
    """Draw physically-motivated single-transit parameters."""
    while True:
        rp = float(np.exp(rng.uniform(math.log(RP_RANGE[0]), math.log(RP_RANGE[1]))))
        period = rng.uniform(*P_RANGE)
        b = rng.uniform(*B_RANGE)
        rho = rng.uniform(*RHO_RANGE)
        aRs = a_over_rs(period, rho)
        if b >= (1.0 + rp):
            continue
        inc = math.acos(b / aRs)
        T14 = transit_duration_days(period, aRs, rp, b, inc)
        if not (0.02 < T14 < MAX_T14_FRAC * WINDOW_DAYS):
            continue
        # Epoch placed so the whole transit sits inside the window with baseline.
        max_t0 = min(T0_HALF, WINDOW_DAYS / 2.0 - T14 / 2.0 - 0.05)
        if max_t0 <= 0:
            continue
        t0 = rng.uniform(-max_t0, max_t0)
        u1 = LD_U[0] + rng.uniform(-0.1, 0.1)
        u2 = LD_U[1] + rng.uniform(-0.1, 0.1)
        return dict(rp=rp, period=period, b=b, rho=rho, aRs=aRs, inc=inc,
                    T14=T14, t0=t0, u1=u1, u2=u2)


def transit_model(par):
    """Evaluate the batman analytic transit model on the window time grid."""
    bp = batman.TransitParams()
    bp.t0 = par["t0"]
    bp.per = par["period"]
    bp.rp = par["rp"]
    bp.a = par["aRs"]
    bp.inc = math.degrees(par["inc"])
    bp.ecc = 0.0
    bp.w = 90.0
    bp.u = [par["u1"], par["u2"]]
    bp.limb_dark = "quadratic"
    m = batman.TransitModel(bp, _TGRID)
    return m.light_curve(bp)


def inject(window, par):
    """Multiply a clean window by a transit model; return flux and derived SNR."""
    model = transit_model(par)
    flux = window["flux"].astype(np.float64) * model
    depth = par["rp"] ** 2                     # approximate fractional depth
    n_in = int(np.sum(model < 1.0 - 1e-6))     # in-transit resampled cadences
    sig = window["sigma"]
    snr = depth * math.sqrt(max(n_in, 1)) / sig
    return flux.astype(np.float32), depth, snr, n_in


def normalize_input(flux):
    """Per-window standardisation: centre by median, scale by robust noise.

    A transit of fractional depth delta appears as a dip of magnitude
    delta/sigma, i.e. the network operates in SNR (noise-relative) space, which
    generalises across stars of different photometric precision.
    """
    flux = np.asarray(flux, dtype=np.float64)
    med = np.median(flux)
    sig = robust_std(flux)
    return ((flux - med) / sig).astype(np.float32)


def add_edge_ramp(flux, rng):
    """Add an exponential settling ramp at one window edge (common TESS systematic)."""
    flux = flux.copy()
    amp = rng.uniform(2e-3, 1.2e-2) * rng.choice([-1.0, 1.0])
    tau = rng.uniform(0.05, 0.25) * L
    idx = np.arange(L)
    if rng.random() < 0.5:
        ramp = amp * np.exp(-idx / tau)                 # ramp at start
    else:
        ramp = amp * np.exp(-(L - 1 - idx) / tau)       # ramp at end
    return flux * (1.0 + ramp)


def add_outliers(flux, rng, sigma):
    """Add a few single-cadence outliers (cosmic rays / momentum-dump spikes)."""
    flux = flux.copy()
    n = rng.integers(1, 5)
    for _ in range(n):
        k = rng.integers(0, L)
        amp = rng.uniform(5.0, 12.0) * sigma * rng.choice([-1.0, 1.0])
        flux[k] += amp
    return flux


def build_dataset(pool, n_pos, n_neg, rng, record_meta=False):
    """Construct a balanced dataset from a pool of clean windows.

    Positives: clean window * batman single transit.
    Negatives: clean windows, edge-ramp windows, single-outlier windows.
    """
    X, y = [], []
    meta = []
    npool = len(pool)
    # Positives
    for _ in range(n_pos):
        w = pool[rng.integers(0, npool)]
        par = sample_transit_params(rng)
        flux, depth, snr, n_in = inject(w, par)
        X.append(normalize_input(flux))
        y.append(1.0)
        if record_meta:
            meta.append(dict(depth=depth, snr=snr, T14=par["T14"], rp=par["rp"],
                             b=par["b"], period=par["period"], n_in=n_in))
    # Negatives (mixture: plain / edge ramp / outliers)
    for _ in range(n_neg):
        w = pool[rng.integers(0, npool)]
        f = w["flux"].astype(np.float64)
        r = rng.random()
        if r < 0.5:
            fn = f
        elif r < 0.78:
            fn = add_edge_ramp(f, rng)
        else:
            fn = add_outliers(f, rng, w["sigma"])
        X.append(normalize_input(fn))
        y.append(0.0)
        if record_meta:
            meta.append(dict(depth=0.0, snr=0.0, T14=0.0, rp=0.0, b=0.0,
                             period=0.0, n_in=0))
    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, dtype=np.float32)
    return X, y, meta


# ------------------------------- 3. 1-D CNN --------------------------------
class MonoTransitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
            nn.MaxPool1d(2),                                          # 512 -> 256
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),                                          # 256 -> 128
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),                                          # 128 -> 64
            nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),                                  # 64 -> 1
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(-1)


def train_cnn(Xtr, ytr, Xva, yva):
    model = MonoTransitCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    Xtr_t = torch.from_numpy(Xtr).unsqueeze(1)
    ytr_t = torch.from_numpy(ytr)
    Xva_t = torch.from_numpy(Xva).unsqueeze(1).to(DEVICE)
    yva_t = torch.from_numpy(yva).to(DEVICE)

    n = Xtr_t.shape[0]
    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            xb = Xtr_t[idx].to(DEVICE)
            yb = ytr_t[idx].to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        tr_loss = tot / n
        model.eval()
        with torch.no_grad():
            vout = model(Xva_t)
            vloss = loss_fn(vout, yva_t).item()
            vprob = torch.sigmoid(vout).cpu().numpy()
        vauc = roc_auc_score(yva, vprob)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vloss)
        history["val_auc"].append(vauc)
        if ep % 5 == 0 or ep == EPOCHS - 1:
            log(f"epoch {ep:2d}  train_loss={tr_loss:.4f}  val_loss={vloss:.4f}  val_auc={vauc:.4f}")
    return model, history


@torch.no_grad()
def predict_prob(model, X):
    model.eval()
    out = []
    Xt = torch.from_numpy(X).unsqueeze(1)
    for i in range(0, Xt.shape[0], 1024):
        xb = Xt[i:i + 1024].to(DEVICE)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


# --------------------------- 4. Injection-recovery -------------------------
def binomial_err(k, n):
    if n == 0:
        return 0.0
    p = k / n
    return math.sqrt(max(p * (1 - p), 0.0) / n)


def recovery_table(snr_arr, depth_arr, pred_pos, edges, key="snr"):
    """Completeness (recovered fraction) within bins of SNR or depth."""
    vals = snr_arr if key == "snr" else depth_arr
    centers, rate, err, counts = [], [], [], []
    for i in range(len(edges) - 1):
        m = (vals >= edges[i]) & (vals < edges[i + 1])
        n = int(np.sum(m))
        if n < 10:
            continue
        k = int(np.sum(pred_pos[m]))
        centers.append(0.5 * (edges[i] + edges[i + 1]))
        rate.append(k / n)
        err.append(binomial_err(k, n))
        counts.append(n)
    return np.array(centers), np.array(rate), np.array(err), np.array(counts)


# ------------------------------- 5. Real scan ------------------------------
def scan_lightcurve(model, name, sector, t, f, threshold):
    """Slide a window across a real light curve and score each position."""
    rows = []
    t_end = t[-1]
    start = t[0]
    dt_cad = WINDOW_DAYS / L
    Xs, starts = [], []
    while start + WINDOW_DAYS <= t_end + 1e-9:
        m = (t >= start) & (t < start + WINDOW_DAYS)
        tt, ff = t[m], f[m]
        expected = WINDOW_DAYS / (2.0 / 1440.0)
        if len(tt) / expected >= MIN_COVERAGE and len(tt) >= 50:
            grid = start + (np.arange(L) + 0.5) * dt_cad
            fr = np.interp(grid, tt, ff)
            Xs.append(normalize_input(fr))
            starts.append(float(start))
        start += SCAN_STRIDE_DAYS
    if not Xs:
        return rows
    probs = predict_prob(model, np.stack(Xs).astype(np.float32))
    for s, p in zip(starts, probs):
        rows.append(dict(star=name, sector=int(sector),
                         t_start_btjd=s, t_center_btjd=s + WINDOW_DAYS / 2.0,
                         score=float(p), above_threshold=bool(p >= threshold)))
    return rows


# --------------------------------- Plots -----------------------------------
def plot_injection_example(window, par, path):
    clean = window["flux"]
    model = transit_model(par)
    injected = clean * model
    depth_ppm = par["rp"] ** 2 * 1e6
    t = _TGRID * 24.0  # hours from window centre
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(t, clean, ".", ms=2, color="0.5")
    ax[0].axhline(1.0, color="k", lw=0.6, alpha=0.5)
    ax[0].set_ylabel("Normalised flux")
    ax[0].set_title(f"Real quiet TESS window  ({window['star']}, Sector {window['sector']})")
    ax[1].plot(t, injected, ".", ms=2, color="C0")
    ax[1].plot(t, model, "-", color="C3", lw=1.5, label="batman model")
    ax[1].axhline(1.0, color="k", lw=0.6, alpha=0.5)
    ax[1].set_ylabel("Normalised flux")
    ax[1].set_xlabel("Time from window centre (hours)")
    ax[1].set_title(f"After synthetic single-transit injection "
                    f"(depth {depth_ppm:.0f} ppm, T14 {par['T14']*24:.1f} h, b={par['b']:.2f})")
    ax[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_recovery(snr_c, snr_r, snr_e, dep_c, dep_r, dep_e, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ax[0].errorbar(dep_c * 1e6, dep_r, yerr=dep_e, fmt="o-", color="C0", capsize=3)
    ax[0].set_xlabel("Injected transit depth (ppm)")
    ax[0].set_ylabel("Recovery fraction (completeness)")
    ax[0].set_title("Injection-recovery vs depth")
    ax[0].set_xscale("log")
    ax[0].set_ylim(-0.03, 1.03)
    ax[0].grid(alpha=0.3, which="both")
    ax[1].errorbar(snr_c, snr_r, yerr=snr_e, fmt="s-", color="C2", capsize=3)
    ax[1].set_xlabel("Single-event SNR")
    ax[1].set_ylabel("Recovery fraction (completeness)")
    ax[1].set_title("Injection-recovery vs SNR")
    ax[1].set_ylim(-0.03, 1.03)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc(y_true, y_prob, auc, history, path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ax[0].plot(fpr, tpr, color="C0", lw=2, label=f"AUC = {auc:.4f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6)
    ax[0].set_xlabel("False-positive rate")
    ax[0].set_ylabel("True-positive rate")
    ax[0].set_title("ROC (held-out synthetic test set)")
    ax[0].legend(loc="lower right")
    ax[0].grid(alpha=0.3)
    ep = np.arange(len(history["train_loss"]))
    ax[1].plot(ep, history["train_loss"], color="C1", label="train loss")
    ax[1].plot(ep, history["val_loss"], color="C3", label="val loss")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("BCE loss")
    ax[1].set_title("Training curve")
    ax[1].legend(loc="upper right")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------- Main -----------------------------------
def main():
    t_start = time.time()
    log(f"Device: {DEVICE}")

    # ---- Backgrounds (with processed-window cache) ----
    cache_npz = os.path.join(DATA, "windows.npz")
    if os.path.exists(cache_npz):
        log("Loading cached processed windows ...")
        z = np.load(cache_npz, allow_pickle=True)
        windows = list(z["windows"])
        n_lightcurves = int(z["n_lightcurves"])
    else:
        raw = acquire_backgrounds()
        n_lightcurves = len(raw)
        log("Processing (clean / normalise / flatten / window) ...")
        processed = []
        for name, sector, lc in raw:
            pr = process_lightcurve(name, sector, lc)
            if pr is not None:
                processed.append((name, sector, pr))
        windows = make_windows(processed)
        np.savez(cache_npz, windows=np.array(windows, dtype=object),
                 n_lightcurves=n_lightcurves)
        log(f"Cached {len(windows)} windows to {cache_npz}")

    stars = sorted(set(w["star"] for w in windows))
    log(f"{n_lightcurves} light curves -> {len(windows)} clean windows "
        f"from {len(stars)} stars.")
    if len(windows) < 40:
        raise RuntimeError("Too few background windows; adjust settings.")

    # ---- Star-level train/test split (no star in both pools) ----
    rng = np.random.default_rng(SEED)
    stars_shuffled = list(stars)
    rng.shuffle(stars_shuffled)
    n_test_stars = max(2, int(round(TEST_STAR_FRACTION * len(stars_shuffled))))
    test_stars = set(stars_shuffled[:n_test_stars])
    train_stars = set(stars_shuffled[n_test_stars:])
    train_pool = [w for w in windows if w["star"] in train_stars]
    test_pool = [w for w in windows if w["star"] in test_stars]
    log(f"Split: {len(train_stars)} train stars ({len(train_pool)} windows) / "
        f"{len(test_stars)} test stars ({len(test_pool)} windows).")

    # ---- Build datasets ----
    log("Building synthetic training and test datasets (batman injection) ...")
    Xtr, ytr, _ = build_dataset(train_pool, N_POS_TRAIN, N_NEG_TRAIN, rng)
    Xte, yte, meta_te = build_dataset(test_pool, N_POS_TEST, N_NEG_TEST, rng,
                                      record_meta=True)
    snr_arr = np.array([m["snr"] for m in meta_te], dtype=np.float64)
    depth_arr = np.array([m["depth"] for m in meta_te], dtype=np.float64)
    pos_mask = yte > 0.5
    log(f"Train: {Xtr.shape[0]} examples. Test: {Xte.shape[0]} examples "
        f"({int(pos_mask.sum())} positives).")
    log(f"Positive SNR percentiles [5,50,95]: "
        f"{np.percentile(snr_arr[pos_mask], [5,50,95]).round(2).tolist()}")

    # ---- Train ----
    log("Training 1-D CNN ...")
    model, history = train_cnn(Xtr, ytr, Xte, yte)
    torch.save(model.state_dict(), os.path.join(MODELS, "monotransit_cnn.pt"))

    # ---- Evaluate ----
    prob_te = predict_prob(model, Xte)
    auc = float(roc_auc_score(yte, prob_te))
    log(f"Held-out test ROC-AUC = {auc:.4f}")

    # Operating threshold at target false-positive rate (on test negatives).
    neg_prob = prob_te[~pos_mask]
    threshold = float(np.quantile(neg_prob, 1.0 - TARGET_FPR))
    pos_prob = prob_te[pos_mask]
    completeness_at_thr = float(np.mean(pos_prob >= threshold))
    achieved_fpr = float(np.mean(neg_prob >= threshold))
    log(f"Operating point: threshold={threshold:.4f}, FPR={achieved_fpr:.4f}, "
        f"completeness={completeness_at_thr:.4f}")

    # Injection-recovery: recovered = positive prediction at the operating point.
    pred_pos_te = prob_te >= threshold
    snr_pos = snr_arr[pos_mask]
    depth_pos = depth_arr[pos_mask]
    pred_pos_only = pred_pos_te[pos_mask]

    snr_edges = np.array([0, 3, 5, 7, 9, 12, 16, 22, 30, 45, 100])
    depth_edges = np.logspace(math.log10(RP_RANGE[0] ** 2),
                              math.log10(RP_RANGE[1] ** 2), 11)
    snr_c, snr_r, snr_e, snr_n = recovery_table(snr_pos, depth_pos, pred_pos_only,
                                                snr_edges, key="snr")
    dep_c, dep_r, dep_e, dep_n = recovery_table(snr_pos, depth_pos, pred_pos_only,
                                                depth_edges, key="depth")

    # ---- Figures ----
    log("Rendering figures ...")
    ex_rng = np.random.default_rng(SEED + 7)
    # choose a clear, moderately deep example for illustration
    ex_window = test_pool[ex_rng.integers(0, len(test_pool))]
    ex_par = None
    for _ in range(200):
        p = sample_transit_params(ex_rng)
        if 0.05 < p["rp"] < 0.09 and p["b"] < 0.5 and 0.15 < p["T14"] < 0.35:
            ex_par = p
            break
    if ex_par is None:
        ex_par = sample_transit_params(ex_rng)
    plot_injection_example(ex_window, ex_par, os.path.join(OUT, "injection_example.png"))
    plot_recovery(snr_c, snr_r, snr_e, dep_c, dep_r, dep_e,
                  os.path.join(OUT, "recovery_curve.png"))
    plot_roc(yte, prob_te, auc, history, os.path.join(OUT, "roc.png"))

    # ---- Scan real held-out light curves ----
    log("Scanning real held-out light curves for candidate single transits ...")
    scan_rows = []
    scanned_lcs = []
    # Rebuild a couple of raw held-out light curves from cache for scanning.
    scan_stars = sorted(test_stars)
    try:
        for name in scan_stars[:3]:
            sr = lk.search_lightcurve(name, author="SPOC", cadence=120)
            if sr is None or len(sr) == 0:
                continue
            lc = sr[0].download(download_dir=CACHE, flux_column="pdcsap_flux",
                                quality_bitmask="default")
            mission = str(sr.table["mission"][0])
            m = re.search(r"Sector\s*(\d+)", mission)
            sector = int(m.group(1)) if m else -1
            pr = process_lightcurve(name, sector, lc)
            if pr is None:
                continue
            t, f = pr
            rows = scan_lightcurve(model, name, sector, t, f, threshold)
            scan_rows.extend(rows)
            scanned_lcs.append(f"{name} S{sector}")
    except Exception as e:
        log(f"Scan step encountered an issue: {type(e).__name__}: {e}")

    n_candidates = int(sum(r["above_threshold"] for r in scan_rows))
    # Write candidates.csv: windows above threshold; if none, list the highest
    # scoring windows for transparency (all clearly marked as needing vetting).
    scan_rows_sorted = sorted(scan_rows, key=lambda r: r["score"], reverse=True)
    csv_path = os.path.join(OUT, "candidates.csv")
    with open(csv_path, "w") as fh:
        fh.write("star,sector,t_start_btjd,t_center_btjd,score,above_threshold,note\n")
        listed = [r for r in scan_rows_sorted if r["above_threshold"]]
        if not listed:
            listed = scan_rows_sorted[:10]
        note = "candidate_requires_vetting"
        for r in listed:
            fh.write(f"{r['star']},{r['sector']},{r['t_start_btjd']:.6f},"
                     f"{r['t_center_btjd']:.6f},{r['score']:.4f},"
                     f"{int(r['above_threshold'])},{note}\n")
    log(f"Scanned {len(scanned_lcs)} light curves, {len(scan_rows)} windows, "
        f"{n_candidates} above threshold.")

    # ---- Sanity check: scan recovers a KNOWN injected transit on a full LC ----
    scan_inject_recovered = None
    if scanned_lcs:
        try:
            name = scan_stars[0]
            sr = lk.search_lightcurve(name, author="SPOC", cadence=120)
            lc = sr[0].download(download_dir=CACHE, flux_column="pdcsap_flux",
                                quality_bitmask="default")
            mission = str(sr.table["mission"][0])
            mm = re.search(r"Sector\s*(\d+)", mission)
            sector = int(mm.group(1)) if mm else -1
            pr = process_lightcurve(name, sector, lc)
            t, f = pr
            # Inject a clear transit at a chosen mid-sector epoch.
            inj_par = None
            for _ in range(200):
                p = sample_transit_params(ex_rng)
                if p["rp"] > 0.06 and p["b"] < 0.4:
                    inj_par = p
                    break
            t_mid = 0.5 * (t[0] + t[-1])
            bp = batman.TransitParams()
            bp.t0 = t_mid; bp.per = inj_par["period"]; bp.rp = inj_par["rp"]
            bp.a = inj_par["aRs"]; bp.inc = math.degrees(inj_par["inc"])
            bp.ecc = 0.0; bp.w = 90.0; bp.u = [inj_par["u1"], inj_par["u2"]]
            bp.limb_dark = "quadratic"
            f_inj = f * batman.TransitModel(bp, t).light_curve(bp)
            rows = scan_lightcurve(model, name, sector, t, f_inj, threshold)
            # recovered if a window whose centre is near t_mid scores above threshold
            near = [r for r in rows if abs(r["t_center_btjd"] - t_mid) < WINDOW_DAYS / 2]
            scan_inject_recovered = bool(any(r["above_threshold"] for r in near))
            log(f"Full-LC injection sanity check: recovered={scan_inject_recovered}")
        except Exception as e:
            log(f"Injection sanity check issue: {type(e).__name__}: {e}")

    # ---- Summary JSON ----
    summary = dict(
        description="Single-transit (monotransit) detection in TESS light curves "
                    "with a 1-D CNN trained by synthetic batman transit injection.",
        data=dict(
            n_background_lightcurves=n_lightcurves,
            n_background_windows=len(windows),
            n_stars=len(stars),
            stars=stars,
            window_days=WINDOW_DAYS,
            resampled_length=L,
        ),
        split=dict(
            train_stars=sorted(train_stars), test_stars=sorted(test_stars),
            n_train_windows=len(train_pool), n_test_windows=len(test_pool),
        ),
        dataset=dict(
            n_train=int(Xtr.shape[0]), n_test=int(Xte.shape[0]),
            n_pos_train=N_POS_TRAIN, n_neg_train=N_NEG_TRAIN,
            n_pos_test=N_POS_TEST, n_neg_test=N_NEG_TEST,
            pos_snr_pctl_5_50_95=np.percentile(snr_arr[pos_mask], [5, 50, 95]).round(3).tolist(),
        ),
        cnn=dict(
            device=str(DEVICE), epochs=EPOCHS, batch=BATCH, lr=LR,
            final_train_loss=history["train_loss"][-1],
            final_val_loss=history["val_loss"][-1],
        ),
        results=dict(
            roc_auc=auc,
            operating_target_fpr=TARGET_FPR,
            operating_threshold=threshold,
            operating_achieved_fpr=achieved_fpr,
            completeness_at_operating_point=completeness_at_thr,
            recovery_vs_snr=[dict(snr=float(c), recovery=float(r), err=float(e), n=int(n))
                             for c, r, e, n in zip(snr_c, snr_r, snr_e, snr_n)],
            recovery_vs_depth_ppm=[dict(depth_ppm=float(c * 1e6), recovery=float(r),
                                        err=float(e), n=int(n))
                                   for c, r, e, n in zip(dep_c, dep_r, dep_e, dep_n)],
        ),
        scan=dict(
            scanned_lightcurves=scanned_lcs,
            n_windows_scanned=len(scan_rows),
            n_candidates_above_threshold=n_candidates,
            full_lc_injection_recovered=scan_inject_recovered,
        ),
        note="Transits are SYNTHETIC (batman); stellar backgrounds are REAL TESS "
             "SPOC light curves. Candidates require standard vetting.",
        runtime_seconds=round(time.time() - t_start, 1),
    )
    with open(os.path.join(OUT, "run_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    log("=== DONE ===")
    log(f"AUC={auc:.4f}  completeness@FPR{TARGET_FPR}={completeness_at_thr:.3f}  "
        f"candidates={n_candidates}  runtime={summary['runtime_seconds']}s")
    return summary


if __name__ == "__main__":
    main()
