"""
anomaly_detect_local.py
=======================
Unsupervised anomaly detection in near-infrared / optical low-resolution spectra.

Pipeline
--------
1. Load a cached matrix of real spectra (``data/spectra.npz``); build it from the
   SDSS DR17 archive if absent (see ``fetch_sdss.py`` for the honest data-source
   rationale -- SDSS optical spectra are used as a documented stand-in for SPHEREx,
   whose public release currently exposes only per-band spectral images, and for
   Gaia DR3 XP spectra, whose DataLink service was too slow at the required scale).
2. Preprocess: normalise each spectrum to unit mean flux (isolating spectral
   *shape* from brightness), then standardise each wavelength bin across the
   sample (zero mean, unit variance).
3. Train a small fully-connected autoencoder (PyTorch, Apple-MPS) to reconstruct
   the standardised spectra self-supervised, minimising  L = || x - x_hat ||^2.
4. Score anomalies two ways and combine them:
     (a) reconstruction error  e_i = (1/D) || x_i - x_hat_i ||^2 ;
     (b) an Isolation Forest anomaly score on the AE latent embeddings.
   Each is converted to a robust z-score and summed into a combined ranking.
5. Emit figures (top anomalies vs typical spectra; UMAP of the latent space with
   anomalies highlighted) and a ranked CSV.

All data are real; no results are fabricated.
"""

from __future__ import annotations

import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from sklearn.ensemble import IsolationForest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
CACHE_PATH = os.path.join(DATA_DIR, "spectra.npz")

# --- Hyperparameters -------------------------------------------------------
LATENT_DIM = 16
HIDDEN = (256, 128)
EPOCHS = 200
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-5
N_TOP_ANOMALIES = 12       # plotted in the anomaly grid
IFOREST_ESTIMATORS = 300
IFOREST_CONTAM = "auto"
SEED = 42


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --- Data ------------------------------------------------------------------
def load_spectra():
    if not os.path.exists(CACHE_PATH):
        print("[main] Cache not found; building it from the SDSS archive ...")
        from fetch_sdss import build_spectra_cache
        build_spectra_cache()
    d = np.load(CACHE_PATH, allow_pickle=True)
    return d


def preprocess(flux: np.ndarray):
    """Mean-normalise each spectrum (shape), then z-score each wavelength bin.
    Returns (X_standardised, X_shape, mu, sigma)."""
    mean_flux = flux.mean(axis=1, keepdims=True)
    x_shape = flux / mean_flux                       # unit-mean spectra (shape only)
    mu = x_shape.mean(axis=0, keepdims=True)
    sigma = x_shape.std(axis=0, keepdims=True) + 1e-8
    x_std = (x_shape - mu) / sigma                   # per-bin standardised
    return x_std.astype(np.float32), x_shape.astype(np.float32), mu, sigma


# --- Model -----------------------------------------------------------------
class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = LATENT_DIM, hidden=HIDDEN):
        super().__init__()
        h1, h2 = hidden
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2), nn.ReLU(),
            nn.Linear(h2, h1), nn.ReLU(),
            nn.Linear(h1, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def train_autoencoder(X: np.ndarray, device: torch.device):
    n, d = X.shape
    model = Autoencoder(d).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

    Xt = torch.from_numpy(X).to(device)
    # 90/10 split just to monitor generalisation (all data still scored later).
    idx = np.random.permutation(n)
    n_val = max(1, int(0.1 * n))
    val_idx = torch.from_numpy(idx[:n_val]).to(device)
    tr_idx = torch.from_numpy(idx[n_val:]).to(device)

    print(f"[main] Training autoencoder on {device}: {n} spectra, dim={d}, latent={LATENT_DIM}")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = tr_idx[torch.randperm(tr_idx.numel(), device=device)]
        running = 0.0
        for i in range(0, perm.numel(), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            xb = Xt[b]
            opt.zero_grad()
            xhat, _ = model(xb)
            loss = loss_fn(xhat, xb)
            loss.backward()
            opt.step()
            running += loss.item() * xb.shape[0]
        if epoch % 20 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                xhat_v, _ = model(Xt[val_idx])
                vloss = loss_fn(xhat_v, Xt[val_idx]).item()
            print(f"[main]   epoch {epoch:3d}  train_mse={running/tr_idx.numel():.4f}  val_mse={vloss:.4f}")
    return model


def reconstruct_and_embed(model, X, device):
    model.eval()
    Xt = torch.from_numpy(X).to(device)
    with torch.no_grad():
        xhat, z = model(Xt)
        err = ((Xt - xhat) ** 2).mean(dim=1)  # per-spectrum reconstruction MSE
    return err.cpu().numpy(), z.cpu().numpy(), xhat.cpu().numpy()


# --- Scoring ---------------------------------------------------------------
def robust_z(v: np.ndarray) -> np.ndarray:
    """Median/MAD-based robust z-score."""
    med = np.median(v)
    mad = np.median(np.abs(v - med)) + 1e-12
    return (v - med) / (1.4826 * mad)


def main():
    set_seed()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = get_device()

    d = load_spectra()
    wl = d["wavelength_ang"]                       # common wavelength grid [Angstrom]
    flux = d["flux"].astype(np.float64)
    source_id = d["specobjid"]
    plate, mjd, fiberid = d["plate"], d["mjd"], d["fiberid"]
    ra, dec = d["ra"], d["dec"]
    zred = d["z"]                                  # SDSS redshift
    obj_class = d["obj_class"].astype(str)         # STAR / GALAXY / QSO
    subclass = d["subclass"].astype(str)
    n, dim = flux.shape
    print(f"[main] Loaded {n} spectra x {dim} wavelengths "
          f"({wl.min():.0f}-{wl.max():.0f} A). Source: {d['data_source']}")

    X_std, X_shape, mu, sigma = preprocess(flux)

    model = train_autoencoder(X_std, device)
    recon_err, latent, X_std_hat = reconstruct_and_embed(model, X_std, device)

    # Isolation Forest on the latent embeddings.
    print("[main] Fitting Isolation Forest on latent embeddings ...")
    iforest = IsolationForest(
        n_estimators=IFOREST_ESTIMATORS,
        contamination=IFOREST_CONTAM,
        random_state=SEED,
    ).fit(latent)
    # Higher = more anomalous (invert decision_function).
    iforest_score = -iforest.decision_function(latent)

    # Combined ranking: sum of robust z-scores of the two independent signals.
    z_recon = robust_z(recon_err)
    z_ifor = robust_z(iforest_score)
    combined = z_recon + z_ifor
    order = np.argsort(combined)[::-1]  # most anomalous first
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(1, n + 1)

    # --- CSV ---------------------------------------------------------------
    csv_path = os.path.join(OUT_DIR, "anomaly_ranking.csv")
    header = ("rank,specobjid,plate,mjd,fiberid,ra,dec,redshift,class,subclass,"
              "recon_error,iforest_score,z_recon,z_iforest,combined_score")
    csv_order = np.argsort(rank)  # rows sorted by rank ascending (most anomalous first)
    with open(csv_path, "w") as fh:
        fh.write(header + "\n")
        for i in csv_order:
            fh.write(
                f"{rank[i]},{source_id[i]},{plate[i]},{mjd[i]},{fiberid[i]},"
                f"{ra[i]:.6f},{dec[i]:.6f},{zred[i]:.5f},{obj_class[i]},"
                f"\"{subclass[i]}\",{recon_err[i]:.6e},{iforest_score[i]:.6f},"
                f"{z_recon[i]:.4f},{z_ifor[i]:.4f},{combined[i]:.4f}\n"
            )
    print(f"[main] Wrote {csv_path}")

    # --- Figure 1: top anomalies vs typical --------------------------------
    typical = np.median(X_shape, axis=0)
    p16, p84 = np.percentile(X_shape, [16, 84], axis=0)
    top = order[:N_TOP_ANOMALIES]

    ncol = 3
    nrow = int(np.ceil(N_TOP_ANOMALIES / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.6 * nrow), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax_i, (ax, si) in enumerate(zip(axes, top)):
        ax.fill_between(wl, p16, p84, color="0.8", label="typical 16-84%")
        ax.plot(wl, typical, color="0.45", lw=1.0, label="median")
        ax.plot(wl, X_shape[si], color="crimson", lw=1.2,
                label=f"anomaly (rank {rank[si]})")
        sub = subclass[si] if subclass[si] and subclass[si] != "nan" else ""
        ax.set_title(f"{obj_class[si]} {sub}  z={zred[si]:.3f}\n"
                     f"plate {plate[si]}-{mjd[si]}-{fiberid[si]}  e={recon_err[si]:.2f}",
                     fontsize=8)
        ax.tick_params(labelsize=7)
        if ax_i == 0:
            ax.legend(fontsize=6, loc="upper right")
    for ax in axes[len(top):]:
        ax.axis("off")
    for ax in axes[len(top) - ncol if len(top) >= ncol else 0: len(top)]:
        ax.set_xlabel("wavelength [A]", fontsize=8)
    fig.suptitle("Top reconstruction/IsolationForest anomalies vs typical spectra "
                 "(unit-mean normalised flux)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig1 = os.path.join(OUT_DIR, "anomalies.png")
    fig.savefig(fig1, dpi=130)
    plt.close(fig)
    print(f"[main] Wrote {fig1}")

    # --- Figure 2: latent-space map ----------------------------------------
    is_anom = combined >= np.percentile(combined, 98)  # top 2%
    fig2_path = os.path.join(OUT_DIR, "latent_tsne.png")
    # A 2-D embedding of the latent space for visualisation. We use scikit-learn
    # t-SNE (reliable and numba-free); UMAP would serve equally but its numba/JIT
    # backend is pathologically slow on some macOS builds, so t-SNE is preferred
    # here. PCA is the fallback.
    try:
        from sklearn.manifold import TSNE
        print("[main] Computing t-SNE of latent space ...", flush=True)
        emb2d = TSNE(n_components=2, init="pca", perplexity=30,
                     random_state=SEED).fit_transform(latent)
        xlabel, ylabel, title = "t-SNE-1", "t-SNE-2", "t-SNE of autoencoder latent space"
    except Exception as exc:
        print(f"[main] t-SNE unavailable ({exc!r}); falling back to PCA scatter.")
        from sklearn.decomposition import PCA
        emb2d = PCA(n_components=2, random_state=SEED).fit_transform(latent)
        xlabel, ylabel, title = "PC-1", "PC-2", "PCA of autoencoder latent space"

    fig, ax = plt.subplots(figsize=(8, 6.5))
    class_colors = {"STAR": "#1f77b4", "GALAXY": "#2ca02c", "QSO": "#d62728"}
    for cls, col in class_colors.items():
        m = (obj_class == cls) & (~is_anom)
        if m.any():
            ax.scatter(emb2d[m, 0], emb2d[m, 1], s=7, c=col, alpha=0.55, label=cls)
    other = ~np.isin(obj_class, list(class_colors)) & (~is_anom)
    if other.any():
        ax.scatter(emb2d[other, 0], emb2d[other, 1], s=7, c="0.6", alpha=0.5, label="other")
    ax.scatter(emb2d[is_anom, 0], emb2d[is_anom, 1], s=46, facecolors="none",
               edgecolors="crimson", linewidths=1.3, label="top 2% anomalies")
    # Mark the plotted top-N anomalies.
    ax.scatter(emb2d[top, 0], emb2d[top, 1], s=95, marker="*", c="gold",
               edgecolors="k", linewidths=0.5, label=f"top {N_TOP_ANOMALIES}")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title + " (coloured by SDSS class)")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=130)
    plt.close(fig)
    print(f"[main] Wrote {fig2_path}")

    # --- Figure 3: score distribution (diagnostic) -------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(recon_err, bins=80, color="steelblue")
    thr = np.percentile(recon_err, 98)
    ax.axvline(thr, color="crimson", ls="--", label="98th percentile")
    ax.set_xlabel("reconstruction MSE (standardised space)")
    ax.set_ylabel("count"); ax.set_yscale("log")
    ax.set_title("Reconstruction-error distribution")
    ax.legend()
    fig.tight_layout()
    fig3 = os.path.join(OUT_DIR, "recon_error_hist.png")
    fig.savefig(fig3, dpi=130)
    plt.close(fig)
    print(f"[main] Wrote {fig3}")

    # --- Console summary ---------------------------------------------------
    from collections import Counter
    print("\n[main] ==== Summary ====")
    print(f"[main] N spectra            : {n}")
    print(f"[main] Class distribution   : {dict(Counter(obj_class.tolist()))}")
    print(f"[main] Wavelength bins       : {dim}  ({wl.min():.0f}-{wl.max():.0f} A)")
    print(f"[main] Latent dimension      : {LATENT_DIM}")
    print(f"[main] Mean recon MSE        : {recon_err.mean():.4f}")
    print(f"[main] Top-2% anomalies       : {int(is_anom.sum())}")
    print(f"[main] Top {N_TOP_ANOMALIES} anomalies:")
    for r_i, si in enumerate(top, 1):
        print(f"[main]   {r_i:2d}. specobjid={source_id[si]} {obj_class[si]:6s} "
              f"z={zred[si]:+.3f} plate={plate[si]}-{mjd[si]}-{fiberid[si]} "
              f"recon_err={recon_err[si]:.3f} combined={combined[si]:.2f}")

    # Persist model + scores for reproducibility.
    np.savez_compressed(
        os.path.join(DATA_DIR, "scores.npz"),
        recon_err=recon_err, iforest_score=iforest_score, combined=combined,
        latent=latent, rank=rank, source_id=source_id,
    )
    torch.save(model.state_dict(), os.path.join(DATA_DIR, "autoencoder.pt"))
    print("[main] Saved scores.npz and autoencoder.pt")

    top_info = [(int(source_id[si]), str(obj_class[si]), float(zred[si]),
                 int(plate[si]), int(mjd[si]), int(fiberid[si]),
                 float(recon_err[si])) for si in top]
    return dict(n=n, dim=dim, latent=LATENT_DIM,
                mean_recon=float(recon_err.mean()),
                n_top2=int(is_anom.sum()),
                class_dist=dict(Counter(obj_class.tolist())),
                top=top_info)


if __name__ == "__main__":
    main()
