"""
Unsupervised search for unusual (anomalous) stellar light curves in TESS.

This script downloads a bounded sample of real TESS light curves via lightkurve,
preprocesses them onto a fixed-length grid, trains a 1-D convolutional autoencoder
(PyTorch, MPS) as a self-supervised reconstruction model, and ranks light curves
by anomaly using two complementary detectors:

  1. Reconstruction error of the autoencoder (a point deviates from the learned
     manifold of "typical" light curves).
  2. An Isolation Forest trained on the autoencoder latent embeddings (a point is
     structurally isolated in the compressed representation).

The two detector scores are combined with robust (median/MAD) z-scores and summed.

All heavy artefacts are cached under data/ so that re-runs do not re-download or
re-train unless the cache is removed.

References are given in README.md and outputs/writeup.md.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

# TESS sector to draw the sample from and the light-curve product family.
# QLP (Quick-Look Pipeline) HLSP light curves are compact FFI-derived products
# (~0.7 MB each), which keeps the total download bounded. To obtain a well-defined,
# bounded sample of DISTINCT stars we take a cone of fixed radius centred on the
# southern ecliptic continuous-viewing region and restrict it to a single sector.
SECTOR = 67
PROVENANCE = "QLP"
OBS_COLLECTION = "HLSP"
CONE_CENTER = "90.0 -66.56"   # near the southern ecliptic pole (ICRS degrees)
CONE_RADIUS = 1.1             # degrees

TARGET_N = 500           # desired number of light curves (bounded)
DOWNLOAD_WORKERS = 8     # parallel download threads
DOWNLOAD_TIME_BUDGET = 700.0  # seconds; stop downloading past this wall-clock budget
LENGTH = 512             # fixed resampled length of each light curve
LATENT_DIM = 16          # autoencoder bottleneck dimension
EPOCHS = 120
BATCH_SIZE = 64
LR = 1.0e-3
SEED = 42

MATRIX_CACHE = DATA_DIR / "lightcurves.npz"
DL_DIR = DATA_DIR / "mast_dl"
DL_DIR.mkdir(exist_ok=True)

rng = np.random.default_rng(SEED)
warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------
# Step 1: obtain a bounded sample of real TESS light curves
# ----------------------------------------------------------------------------
def parse_tic(uri: str) -> str:
    """Extract the TIC identifier from a QLP product filename/URI."""
    base = str(uri).split("/")[-1]
    # e.g. hlsp_qlp_tess_ffi_s0067-0000000031311568_tess_v01_llc.fits
    for tok in base.split("_"):
        if "-" in tok and tok[0] == "s":
            tic = tok.split("-")[-1]
            return str(int(tic))  # strip leading zeros
    return base


def build_product_uris():
    """Query MAST for QLP timeseries in one sector within a bounded cone, then
    resolve the light-curve product URIs (one per distinct target)."""
    from astroquery.mast import Observations

    print(f"  querying MAST: sector {SECTOR}, cone {CONE_CENTER} r={CONE_RADIUS} deg")
    obs = Observations.query_criteria(
        obs_collection=OBS_COLLECTION,
        provenance_name=PROVENANCE,
        dataproduct_type="timeseries",
        sequence_number=SECTOR,
        coordinates=CONE_CENTER,
        radius=CONE_RADIUS,
    )
    print(f"  {len(obs)} QLP observations "
          f"({len(set(str(t) for t in obs['target_name']))} distinct targets)")

    uris = []
    seen = set()
    for i in range(0, len(obs), 100):
        chunk = obs[i : i + 100]
        prod = Observations.get_product_list(chunk)
        prod = Observations.filter_products(
            prod, productType="SCIENCE", extension="fits"
        )
        for uri in prod["dataURI"]:
            tic = parse_tic(uri)
            if tic in seen:
                continue
            seen.add(tic)
            uris.append((tic, str(uri)))
    print(f"  resolved {len(uris)} distinct light-curve products")
    return uris


def _fetch_one(tic, uri):
    """Download (cached) and preprocess a single light curve. Thread worker."""
    import lightkurve as lk
    from astroquery.mast import Observations

    fn = str(uri).split("/")[-1]
    lp = DL_DIR / fn
    for attempt in range(2):
        try:
            if not lp.exists():
                Observations.download_file(uri, local_path=str(lp), cache=True)
            lc = lk.read(str(lp))
            v = preprocess_lightcurve(lc)
            return tic, v
        except Exception:  # noqa: BLE001 - retry once, then give up on this target
            if lp.exists():
                try:
                    lp.unlink()
                except OSError:
                    pass
            if attempt == 1:
                return tic, None
    return tic, None


def download_lightcurves():
    """Download and preprocess up to TARGET_N light curves; return matrix + ids.

    Returns
    -------
    flux_proc : (N, LENGTH) float32
        Centred fractional-flux residual light curves (median-normalised,
        flattened, resampled). Value 0 corresponds to the stellar median.
    ids : list[str]
        Target identifiers (TIC-based).
    meta : dict
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    uris = build_product_uris()
    # Deterministic shuffle so the bounded subsample is not spatially ordered.
    rng.shuffle(uris)

    fluxes = []
    ids = []
    t_start = time.time()
    attempted = 0
    n_target = min(TARGET_N, len(uris))

    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        futures = {ex.submit(_fetch_one, tic, uri): tic for tic, uri in uris}
        for fut in as_completed(futures):
            attempted += 1
            tic, v = fut.result()
            if v is not None:
                fluxes.append(v.astype(np.float32))
                ids.append(f"TIC{tic}")
                if len(fluxes) % 50 == 0:
                    dt = time.time() - t_start
                    print(f"  processed {len(fluxes)}/{n_target} "
                          f"light curves ({dt:.0f}s elapsed)")
            if len(fluxes) >= n_target:
                break
            if time.time() - t_start > DOWNLOAD_TIME_BUDGET:
                print(f"  download time budget reached "
                      f"({attempted} attempted, {len(fluxes)} obtained)")
                break
        # Cancel any still-pending downloads.
        for fut in futures:
            fut.cancel()

    flux_proc = np.vstack(fluxes) if fluxes else np.empty((0, LENGTH), np.float32)
    meta = {
        "sector": SECTOR,
        "provenance": PROVENANCE,
        "cone_center": CONE_CENTER,
        "cone_radius_deg": CONE_RADIUS,
        "n_products_available": len(uris),
        "n_attempted": int(attempted),
        "n_obtained": int(len(fluxes)),
        "download_seconds": round(time.time() - t_start, 1),
    }
    return flux_proc, ids, meta


def preprocess_lightcurve(lc):
    """Median-normalise, flatten (remove slow trends), and resample onto a
    fixed-length uniform-time grid. Returns a centred fractional-flux vector or
    None if the light curve is unusable."""
    try:
        lc = lc.remove_nans()
        if len(lc) < 200:
            return None
        # Median normalisation to fractional flux.
        lc = lc.normalize()
        flux = np.asarray(lc.flux.value, dtype=np.float64)
        time_arr = np.asarray(lc.time.value, dtype=np.float64)
        good = np.isfinite(flux) & np.isfinite(time_arr)
        flux = flux[good]
        time_arr = time_arr[good]
        if len(flux) < 200:
            return None
        # Remove very slow instrumental trends with a wide median filter while
        # preserving sharp/deep astrophysical dips. Window ~ 10% of length (odd).
        w = max(11, int(len(flux) * 0.10) | 1)
        from scipy.ndimage import median_filter

        trend = median_filter(flux, size=w, mode="nearest")
        trend[trend == 0] = np.median(flux)
        flat = flux / trend
        # Resample onto a uniform time grid of fixed LENGTH (linear interp over gaps).
        tg = np.linspace(time_arr.min(), time_arr.max(), LENGTH)
        res = np.interp(tg, time_arr, flat)
        centred = res - np.median(res)  # centre at 0 (fractional deviation)
        if not np.all(np.isfinite(centred)):
            return None
        # Reject flat/degenerate curves.
        if np.nanstd(centred) < 1e-8:
            return None
        return centred
    except Exception:  # noqa: BLE001
        return None


def load_or_build_matrix():
    if MATRIX_CACHE.exists():
        print(f"Loading cached matrix from {MATRIX_CACHE}")
        d = np.load(MATRIX_CACHE, allow_pickle=True)
        return d["flux_proc"], list(d["ids"]), json.loads(str(d["meta"]))
    print("No cache found; downloading TESS light curves from MAST ...")
    flux_proc, ids, meta = download_lightcurves()
    if len(flux_proc) == 0:
        raise RuntimeError("No light curves were obtained; aborting.")
    np.savez_compressed(
        MATRIX_CACHE,
        flux_proc=flux_proc,
        ids=np.array(ids),
        meta=json.dumps(meta),
    )
    print(f"Saved assembled matrix to {MATRIX_CACHE}")
    return flux_proc, ids, meta


# ----------------------------------------------------------------------------
# Step 2: 1-D convolutional autoencoder (PyTorch, MPS)
# ----------------------------------------------------------------------------
def build_model(latent_dim: int, length: int):
    import torch
    import torch.nn as nn

    class ConvAutoencoder(nn.Module):
        def __init__(self, latent_dim: int, length: int):
            super().__init__()
            self.length = length
            self.enc = nn.Sequential(
                nn.Conv1d(1, 16, 7, stride=2, padding=3), nn.ReLU(),   # L/2
                nn.Conv1d(16, 32, 7, stride=2, padding=3), nn.ReLU(),  # L/4
                nn.Conv1d(32, 64, 7, stride=2, padding=3), nn.ReLU(),  # L/8
            )
            self.flat_len = (length // 8) * 64
            self.to_latent = nn.Linear(self.flat_len, latent_dim)
            self.from_latent = nn.Linear(latent_dim, self.flat_len)
            self.dec = nn.Sequential(
                nn.ConvTranspose1d(64, 32, 8, stride=2, padding=3), nn.ReLU(),
                nn.ConvTranspose1d(32, 16, 8, stride=2, padding=3), nn.ReLU(),
                nn.ConvTranspose1d(16, 1, 8, stride=2, padding=3),
            )

        def encode(self, x):
            h = self.enc(x)
            h = h.flatten(1)
            return self.to_latent(h)

        def decode(self, z):
            h = self.from_latent(z)
            h = h.view(h.size(0), 64, self.length // 8)
            return self.dec(h)

        def forward(self, x):
            z = self.encode(x)
            return self.decode(z), z

    return ConvAutoencoder(latent_dim, length)


def train_autoencoder(X, device, epochs, batch_size, lr):
    import torch
    import torch.nn as nn

    torch.manual_seed(SEED)
    model = build_model(LATENT_DIM, LENGTH).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # (N,1,L)
    n = Xt.size(0)
    n_val = max(1, int(0.1 * n))
    perm = torch.randperm(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    Xtr, Xval = Xt[tr_idx], Xt[val_idx]

    history = []
    for ep in range(epochs):
        model.train()
        order = torch.randperm(Xtr.size(0))
        ep_loss = 0.0
        for i in range(0, Xtr.size(0), batch_size):
            b = Xtr[order[i : i + batch_size]].to(device)
            opt.zero_grad()
            out, _ = model(b)
            loss = loss_fn(out, b)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * b.size(0)
        ep_loss /= Xtr.size(0)
        model.eval()
        with torch.no_grad():
            vout, _ = model(Xval.to(device))
            vloss = loss_fn(vout, Xval.to(device)).item()
        history.append((ep_loss, vloss))
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:3d}  train_mse={ep_loss:.5f}  val_mse={vloss:.5f}")
    return model, history


def compute_scores(model, X, device):
    """Return per-sample reconstruction error and latent embeddings."""
    import torch

    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    recon_err = np.zeros(Xt.size(0), dtype=np.float64)
    latents = np.zeros((Xt.size(0), LATENT_DIM), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, Xt.size(0), 256):
            b = Xt[i : i + 256].to(device)
            out, z = model(b)
            err = ((out - b) ** 2).mean(dim=(1, 2)).cpu().numpy()
            recon_err[i : i + b.size(0)] = err
            latents[i : i + b.size(0)] = z.cpu().numpy()
    return recon_err, latents


# ----------------------------------------------------------------------------
# Step 3: anomaly ranking (reconstruction error + Isolation Forest on latents)
# ----------------------------------------------------------------------------
def robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad if mad > 0 else (np.std(x) + 1e-12)
    return (x - med) / scale


def rank_anomalies(recon_err, latents):
    from sklearn.ensemble import IsolationForest

    iso = IsolationForest(
        n_estimators=300, contamination="auto", random_state=SEED
    )
    iso.fit(latents)
    # score_samples: higher = more normal; negate so higher = more anomalous.
    iso_score = -iso.score_samples(latents)

    z_recon = robust_z(recon_err)
    z_iso = robust_z(iso_score)
    combined = z_recon + z_iso
    return combined, z_recon, z_iso, iso_score


# ----------------------------------------------------------------------------
# Step 4: figures and outputs
# ----------------------------------------------------------------------------
def make_outputs(flux_proc, ids, recon_err, latents, combined, z_recon, z_iso,
                 iso_score, meta, history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    N = len(ids)
    order = np.argsort(combined)[::-1]  # most anomalous first
    top12 = order[:12]

    # Robust anomaly threshold on the combined score.
    thr = 4.0  # combined robust z-score (sum of two ~unit-MAD detectors)
    flagged = np.where(combined > thr)[0]
    flagged = flagged[np.argsort(combined[flagged])[::-1]]

    # A "typical" reference light curve: nearest to the median combined score.
    typ_idx = int(np.argmin(np.abs(combined - np.median(combined))))

    # ---- anomalies.png : grid of top-12 anomalies vs a typical curve ----
    fig, axes = plt.subplots(4, 3, figsize=(15, 12))
    axes = axes.ravel()
    for k, idx in enumerate(top12):
        ax = axes[k]
        ax.plot(flux_proc[typ_idx], color="0.75", lw=0.8, label="typical", zorder=1)
        ax.plot(flux_proc[idx], color="C3", lw=0.9, zorder=2)
        ax.set_title(
            f"#{k + 1}  {ids[idx]}\n"
            f"z_comb={combined[idx]:.1f} (z_rec={z_recon[idx]:.1f}, "
            f"z_iso={z_iso[idx]:.1f})",
            fontsize=8,
        )
        ax.set_xticks([])
        ax.tick_params(labelsize=7)
    fig.suptitle(
        "Top 12 anomalous TESS light curves (red) vs a typical curve (grey)\n"
        f"Sector {meta['sector']}, {PROVENANCE} products, N={N}",
        fontsize=12,
    )
    fig.supylabel("Fractional flux residual (median-subtracted)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_DIR / "anomalies.png", dpi=110)
    plt.close(fig)

    # ---- recon_error_hist.png : reconstruction-error distribution + threshold ----
    med = np.median(recon_err)
    mad = np.median(np.abs(recon_err - med))
    err_thr = med + 5.0 * 1.4826 * mad
    n_over_err = int(np.sum(recon_err > err_thr))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(recon_err, bins=80, color="C0", alpha=0.85)
    ax.axvline(err_thr, color="C3", ls="--",
               label=f"robust threshold (median+5*1.4826*MAD)\n"
                     f"{err_thr:.4g}: {n_over_err} curves above")
    ax.set_yscale("log")
    ax.set_xlabel("Autoencoder reconstruction error (mean squared error)")
    ax.set_ylabel("Number of light curves (log scale)")
    ax.set_title("Distribution of autoencoder reconstruction error")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "recon_error_hist.png", dpi=110)
    plt.close(fig)

    # ---- latent_tsne.png : t-SNE of latent space, anomalies highlighted ----
    from sklearn.manifold import TSNE

    perp = float(min(30, max(5, N // 20)))
    emb = TSNE(
        n_components=2, perplexity=perp, init="pca",
        learning_rate="auto", random_state=SEED,
    ).fit_transform(latents)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=combined, cmap="viridis",
                    s=14, alpha=0.8)
    if len(flagged) > 0:
        ax.scatter(emb[flagged, 0], emb[flagged, 1], facecolors="none",
                   edgecolors="C3", s=70, linewidths=1.4,
                   label=f"flagged anomalies (z_comb>{thr:g}): {len(flagged)}")
    ax.set_title("t-SNE of autoencoder latent space "
                 f"(latent dim = {LATENT_DIM})")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("combined robust anomaly score")
    if len(flagged) > 0:
        ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "latent_tsne.png", dpi=110)
    plt.close(fig)

    # ---- anomaly_ranking.csv ----
    import csv

    with open(OUT_DIR / "anomaly_ranking.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["rank", "id", "combined_score", "z_recon", "z_iso",
                     "recon_error", "iso_score", "flagged"])
        for r, idx in enumerate(order, start=1):
            wr.writerow([
                r, ids[idx], f"{combined[idx]:.4f}", f"{z_recon[idx]:.4f}",
                f"{z_iso[idx]:.4f}", f"{recon_err[idx]:.6e}",
                f"{iso_score[idx]:.4f}", int(combined[idx] > thr),
            ])

    # ---- run_summary.json ----
    summary = {
        "sector": meta["sector"],
        "provenance": PROVENANCE,
        "cone_center": meta.get("cone_center"),
        "cone_radius_deg": meta.get("cone_radius_deg"),
        "n_lightcurves": int(N),
        "n_products_available": meta.get("n_products_available"),
        "n_attempted_downloads": meta.get("n_attempted"),
        "download_seconds": meta.get("download_seconds"),
        "resample_length": LENGTH,
        "latent_dim": LATENT_DIM,
        "epochs": EPOCHS,
        "final_train_mse": round(history[-1][0], 6),
        "final_val_mse": round(history[-1][1], 6),
        "combined_score_threshold": thr,
        "n_flagged_combined": int(len(flagged)),
        "recon_error_threshold": float(err_thr),
        "n_over_recon_threshold": n_over_err,
        "top12_ids": [ids[i] for i in top12],
        "top12_combined_scores": [round(float(combined[i]), 3) for i in top12],
        "median_recon_error": float(med),
    }
    with open(OUT_DIR / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    import torch

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    flux_proc, ids, meta = load_or_build_matrix()
    N = len(ids)
    print(f"N light curves = {N}; matrix shape = {flux_proc.shape}")

    # Global (not per-curve) scaling so typical scatter is O(1) while preserving
    # relative amplitudes across curves (large-amplitude curves stay large).
    per_curve_mad = np.median(np.abs(flux_proc), axis=1)
    global_scale = 1.0 / (np.median(per_curve_mad) + 1e-12)
    X = flux_proc * global_scale
    # Guard against non-finite values.
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    model, history = train_autoencoder(X, device, EPOCHS, BATCH_SIZE, LR)
    recon_err, latents = compute_scores(model, X, device)
    combined, z_recon, z_iso, iso_score = rank_anomalies(recon_err, latents)

    summary = make_outputs(
        flux_proc, ids, recon_err, latents, combined, z_recon, z_iso,
        iso_score, meta, history,
    )
    print("\n=== RUN SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
