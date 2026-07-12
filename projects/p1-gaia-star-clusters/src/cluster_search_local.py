#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cluster_search_local.py
=======================

Unsupervised discovery of star clusters and comoving groups in Gaia DR3.

This script queries a several-degree-wide sky region of the Gaia DR3
``gaiadr3.gaia_source`` catalogue that contains at least one well studied open
cluster (NGC 2516 by default), applies standard astrometric quality cuts,
builds a five-dimensional kinematic + parallax feature space, and searches for
over-densities with HDBSCAN.  A two-dimensional UMAP embedding is produced for
visualisation and, optionally, as an alternative clustering space.  The
recovered cluster is cross-matched against the literature (Hunt & Reffert 2023
via VizieR when reachable, otherwise a hard-coded literature reference for
NGC 2516).

All numerical results are computed from the real, downloaded data.  Nothing in
the figures or the printed summary is synthetic.

Author: space-ml-lab / p1-gaia-star-clusters
Run:    python3 src/cluster_search_local.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

# Non-interactive backend so the script runs headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

# UMAP and HDBSCAN emit numba / deprecation chatter that is not relevant here.
warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    """Static configuration for the pipeline.

    The target region is centred on NGC 2516, a nearby (~410 pc), rich, and
    extremely well characterised southern open cluster.  Its large angular size
    and clean separation in proper-motion / parallax space make it an ideal
    benchmark for verifying that the pipeline recovers a *known* object before
    any claim about *candidate* over-densities is made.
    """

    # --- Target / region ---------------------------------------------------
    cluster_name: str = "NGC 2516"
    ra_center: float = 119.517   # deg (J2000), NGC 2516 centre
    dec_center: float = -60.753  # deg (J2000)
    search_radius_deg: float = 2.0  # cone radius

    # Parallax bracket around the cluster distance (NGC 2516 ~ 410 pc ->
    # parallax ~ 2.44 mas).  A generous 1.0-4.0 mas window (250-1000 pc)
    # keeps foreground/background field stars for contrast while bounding the
    # row count.
    parallax_min: float = 1.0    # mas
    parallax_max: float = 4.0    # mas

    # --- Quality cuts ------------------------------------------------------
    parallax_over_error_min: float = 5.0
    ruwe_max: float = 1.4
    g_mag_max: float = 18.0

    # --- Clustering hyper-parameters --------------------------------------
    # Features: pmra, pmdec, parallax, ra, dec  (standardised).
    hdbscan_min_cluster_size: int = 80
    hdbscan_min_samples: int = 20
    umap_n_neighbors: int = 30
    umap_min_dist: float = 0.0
    umap_random_state: int = 42

    # --- I/O ---------------------------------------------------------------
    base_dir: str = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )

    @property
    def data_dir(self) -> str:
        return os.path.join(self.base_dir, "data")

    @property
    def outputs_dir(self) -> str:
        return os.path.join(self.base_dir, "outputs")

    @property
    def cache_csv(self) -> str:
        return os.path.join(self.data_dir, "gaia_region.csv")


# Literature reference values for NGC 2516 (Cantat-Gaudin et al. 2020,
# A&A 640, A1; consistent with Hunt & Reffert 2023).  Used as a fall-back if
# VizieR is unreachable.  Values in mas/yr and mas.
NGC2516_LITERATURE = {
    "name": "NGC 2516",
    "pmra": -4.66,      # mas/yr  (mu_alpha* ; negative per Gaia convention)
    "pmdec": 11.15,     # mas/yr  (mu_delta)
    "parallax": 2.42,   # mas  (~413 pc)
    "source": "Cantat-Gaudin et al. (2020), A&A 640, A1; "
              "consistent with Gaia DR2 mean pm (mu_a*=-4.658, mu_d=+11.152)",
}


# --------------------------------------------------------------------------- #
# Data acquisition
# --------------------------------------------------------------------------- #
def build_adql(cfg: Config) -> str:
    """Construct the ADQL query for the cone search with quality cuts."""
    return f"""
SELECT
    source_id, ra, dec, parallax, parallax_error, parallax_over_error,
    pmra, pmra_error, pmdec, pmdec_error, ruwe,
    phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp
FROM gaiadr3.gaia_source
WHERE
    1 = CONTAINS(
        POINT('ICRS', ra, dec),
        CIRCLE('ICRS', {cfg.ra_center}, {cfg.dec_center}, {cfg.search_radius_deg})
    )
    AND parallax_over_error > {cfg.parallax_over_error_min}
    AND ruwe < {cfg.ruwe_max}
    AND phot_g_mean_mag < {cfg.g_mag_max}
    AND parallax BETWEEN {cfg.parallax_min} AND {cfg.parallax_max}
    AND pmra IS NOT NULL AND pmdec IS NOT NULL AND bp_rp IS NOT NULL
""".strip()


def fetch_gaia(cfg: Config) -> pd.DataFrame:
    """Download the region from the Gaia archive, with on-disk caching."""
    if os.path.exists(cfg.cache_csv):
        print(f"[data] Using cached query result: {cfg.cache_csv}")
        df = pd.read_csv(cfg.cache_csv)
        print(f"[data] Loaded {len(df):,} cached rows.")
        return df

    from astroquery.gaia import Gaia

    Gaia.ROW_LIMIT = -1  # no client-side truncation
    adql = build_adql(cfg)
    print("[data] Submitting asynchronous ADQL job to the Gaia archive ...")
    print(adql)
    t0 = time.time()
    job = Gaia.launch_job_async(adql)
    tbl = job.get_results()
    dt = time.time() - t0
    print(f"[data] Query returned {len(tbl):,} rows in {dt:.1f} s.")

    df = tbl.to_pandas()
    os.makedirs(cfg.data_dir, exist_ok=True)
    df.to_csv(cfg.cache_csv, index=False)
    print(f"[data] Cached to {cfg.cache_csv}")
    return df


# --------------------------------------------------------------------------- #
# Feature engineering + clustering
# --------------------------------------------------------------------------- #
def build_features(df: pd.DataFrame):
    """Return standardised 5-D feature matrix and the fitted scaler.

    Features: pmra, pmdec, parallax, ra, dec.  Position (ra, dec) is included
    at low weight relative to kinematics because open-cluster members are also
    spatially concentrated; standardisation puts every axis on a comparable
    scale (zero mean, unit variance).
    """
    feature_cols = ["pmra", "pmdec", "parallax", "ra", "dec"]
    X_raw = df[feature_cols].to_numpy(dtype=float)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    return X, feature_cols, scaler


def run_hdbscan(X: np.ndarray, cfg: Config):
    """Cluster the standardised feature space with HDBSCAN."""
    import hdbscan

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=cfg.hdbscan_min_cluster_size,
        min_samples=cfg.hdbscan_min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(X)
    return labels, clusterer


def run_umap(X: np.ndarray, cfg: Config) -> np.ndarray:
    """Compute a 2-D UMAP embedding of the standardised feature space.

    Note on the environment: ``umap.__init__`` unconditionally attempts to
    import the optional ``parametric_umap`` sub-module, which in turn does
    ``import tensorflow``. On this machine TensorFlow's native-library
    ``preload_check`` hangs indefinitely (it never raises), so the
    ``try/except ImportError`` guard inside umap cannot fire. We pre-empt this
    by inserting a sentinel ``None`` into ``sys.modules['tensorflow']`` so that
    the optional ``import tensorflow`` raises ``ImportError`` immediately; umap
    then falls back to its dummy ParametricUMAP and the core (non-parametric)
    UMAP used here is unaffected.
    """
    sys.modules.setdefault("tensorflow", None)
    import umap

    reducer = umap.UMAP(
        n_neighbors=cfg.umap_n_neighbors,
        min_dist=cfg.umap_min_dist,
        n_components=2,
        random_state=cfg.umap_random_state,
        metric="euclidean",
    )
    return reducer.fit_transform(X)


# --------------------------------------------------------------------------- #
# Cluster identification + validation
# --------------------------------------------------------------------------- #
def identify_target_cluster(df: pd.DataFrame, labels: np.ndarray, cfg: Config):
    """Select the HDBSCAN cluster whose median (pmra, pmdec, parallax) lies
    closest to the NGC 2516 literature value.  Returns (label, stats-dict)."""
    lit = NGC2516_LITERATURE
    best_label = None
    best_dist = np.inf
    per_cluster = {}

    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        m = labels == lab
        sub = df[m]
        pmra_med = float(np.median(sub["pmra"]))
        pmdec_med = float(np.median(sub["pmdec"]))
        plx_med = float(np.median(sub["parallax"]))
        n = int(m.sum())
        # Distance in proper-motion + parallax space to the literature value.
        d = np.sqrt(
            (pmra_med - lit["pmra"]) ** 2
            + (pmdec_med - lit["pmdec"]) ** 2
            + (plx_med - lit["parallax"]) ** 2
        )
        per_cluster[lab] = {
            "n": n,
            "pmra_med": pmra_med,
            "pmdec_med": pmdec_med,
            "parallax_med": plx_med,
            "dist_to_lit": float(d),
        }
        if d < best_dist:
            best_dist = d
            best_label = lab

    return best_label, per_cluster


def robust_stats(sub: pd.DataFrame) -> dict:
    """Median and robust (MAD-based) dispersion for the member sample."""
    def med_mad(x):
        x = np.asarray(x, dtype=float)
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med))) * 1.4826  # -> sigma estimate
        return med, mad

    pmra_med, pmra_sig = med_mad(sub["pmra"])
    pmdec_med, pmdec_sig = med_mad(sub["pmdec"])
    plx_med, plx_sig = med_mad(sub["parallax"])
    dist_pc = 1000.0 / plx_med
    return {
        "n_members": int(len(sub)),
        "pmra_median": pmra_med,
        "pmra_sigma": pmra_sig,
        "pmdec_median": pmdec_med,
        "pmdec_sigma": pmdec_sig,
        "parallax_median": plx_med,
        "parallax_sigma": plx_sig,
        "distance_pc": dist_pc,
        "ra_median": float(np.median(sub["ra"])),
        "dec_median": float(np.median(sub["dec"])),
    }


def crossmatch_vizier(cfg: Config, member_stats: dict):
    """Attempt to cross-match the recovered centroid against Hunt & Reffert
    (2023) open-cluster catalogue via VizieR.  Returns a dict describing the
    match, or a fall-back dict using the hard-coded literature value if VizieR
    cannot be reached within a short timeout."""
    result = {"method": None, "matched_name": None, "reference": None,
              "lit_pmra": None, "lit_pmdec": None, "lit_parallax": None,
              "delta_pmra": None, "delta_pmdec": None, "delta_parallax": None}
    try:
        from astroquery.vizier import Vizier
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        Vizier.ROW_LIMIT = -1
        Vizier.TIMEOUT = 60
        # Hunt & Reffert (2023), A&A 673, A114 -> VizieR catalogue J/A+A/673/A114
        cats = Vizier.find_catalogs("J/A+A/673/A114")
        cat_key = "J/A+A/673/A114/clusters"
        tables = Vizier(
            columns=["Name", "RA_ICRS", "DE_ICRS", "pmRA", "pmDE", "Plx"],
            row_limit=-1,
        ).get_catalogs(cat_key)
        cat = tables[0].to_pandas()
        # Match on sky position to the recovered centroid.
        target = SkyCoord(member_stats["ra_median"] * u.deg,
                          member_stats["dec_median"] * u.deg)
        catcoord = SkyCoord(cat["RA_ICRS"].to_numpy() * u.deg,
                            cat["DE_ICRS"].to_numpy() * u.deg)
        sep = target.separation(catcoord).deg
        j = int(np.argmin(sep))
        row = cat.iloc[j]
        result.update({
            "method": "VizieR J/A+A/673/A114 (Hunt & Reffert 2023)",
            "matched_name": str(row["Name"]),
            "match_separation_deg": float(sep[j]),
            "reference": "Hunt & Reffert (2023), A&A 673, A114",
            "lit_pmra": float(row["pmRA"]),
            "lit_pmdec": float(row["pmDE"]),
            "lit_parallax": float(row["Plx"]),
        })
    except Exception as exc:  # noqa: BLE001
        lit = NGC2516_LITERATURE
        result.update({
            "method": f"local literature fall-back (VizieR failed: {exc!r})",
            "matched_name": lit["name"],
            "reference": lit["source"],
            "lit_pmra": lit["pmra"],
            "lit_pmdec": lit["pmdec"],
            "lit_parallax": lit["parallax"],
        })

    result["delta_pmra"] = member_stats["pmra_median"] - result["lit_pmra"]
    result["delta_pmdec"] = member_stats["pmdec_median"] - result["lit_pmdec"]
    result["delta_parallax"] = (
        member_stats["parallax_median"] - result["lit_parallax"]
    )
    return result


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _cluster_palette(labels: np.ndarray):
    """Return a stable colour map: noise -> light grey, clusters -> tab colors."""
    uniq = sorted(set(labels))
    cmap = plt.get_cmap("tab20")
    colors = {}
    ci = 0
    for lab in uniq:
        if lab == -1:
            colors[lab] = (0.80, 0.80, 0.80, 0.35)
        else:
            colors[lab] = cmap(ci % 20)
            ci += 1
    return colors


def plot_sky_pm(df, labels, target_label, cfg):
    """Proper-motion vector-point diagram, coloured by HDBSCAN label."""
    colors = _cluster_palette(labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    # Field / noise first.
    noise = labels == -1
    ax.scatter(df.loc[noise, "pmra"], df.loc[noise, "pmdec"],
               s=2, c=[colors[-1]], label="field / noise", rasterized=True)
    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        m = labels == lab
        is_target = lab == target_label
        ax.scatter(df.loc[m, "pmra"], df.loc[m, "pmdec"],
                   s=6 if not is_target else 10,
                   c=[colors[lab]],
                   edgecolors="k" if is_target else "none",
                   linewidths=0.2 if is_target else 0.0,
                   label=(f"{cfg.cluster_name} (cluster {lab})"
                          if is_target else f"cluster {lab}"))
    ax.set_xlabel(r"$\mu_{\alpha^\ast}$ [mas yr$^{-1}$]")
    ax.set_ylabel(r"$\mu_{\delta}$ [mas yr$^{-1}$]")
    ax.set_title("Gaia DR3 proper-motion diagram (HDBSCAN labels)")
    ax.legend(loc="best", fontsize=7, framealpha=0.9, markerscale=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = os.path.join(cfg.outputs_dir, "sky_pm.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[figure] wrote {out}")


def plot_cmd(df, labels, target_label, cfg):
    """Colour-magnitude diagram: cluster members vs a field sample."""
    fig, ax = plt.subplots(figsize=(6, 7))
    member = labels == target_label
    field = ~member
    # Field: subsample for clarity.
    fld = df[field]
    if len(fld) > 15000:
        fld = fld.sample(15000, random_state=0)
    ax.scatter(fld["bp_rp"], fld["phot_g_mean_mag"],
               s=2, c="0.75", alpha=0.4, label="field", rasterized=True)
    ax.scatter(df.loc[member, "bp_rp"], df.loc[member, "phot_g_mean_mag"],
               s=8, c="crimson", edgecolors="k", linewidths=0.15,
               label=f"{cfg.cluster_name} members")
    ax.invert_yaxis()
    ax.set_xlabel(r"$G_{\rm BP}-G_{\rm RP}$ [mag]")
    ax.set_ylabel(r"$G$ [mag]")
    ax.set_title("Colour-magnitude diagram (apparent)")
    ax.legend(loc="best", fontsize=8, markerscale=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = os.path.join(cfg.outputs_dir, "cmd.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[figure] wrote {out}")


def plot_umap(emb, labels, target_label, cfg):
    """UMAP embedding coloured by HDBSCAN label."""
    colors = _cluster_palette(labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    noise = labels == -1
    ax.scatter(emb[noise, 0], emb[noise, 1], s=2, c=[colors[-1]],
               label="field / noise", rasterized=True)
    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        m = labels == lab
        is_target = lab == target_label
        ax.scatter(emb[m, 0], emb[m, 1], s=6 if not is_target else 10,
                   c=[colors[lab]],
                   edgecolors="k" if is_target else "none",
                   linewidths=0.2 if is_target else 0.0,
                   label=(f"{cfg.cluster_name} (cluster {lab})"
                          if is_target else f"cluster {lab}"))
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("UMAP embedding of standardised 5-D features")
    ax.legend(loc="best", fontsize=7, framealpha=0.9, markerscale=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = os.path.join(cfg.outputs_dir, "umap.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[figure] wrote {out}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    cfg = Config()
    os.makedirs(cfg.data_dir, exist_ok=True)
    os.makedirs(cfg.outputs_dir, exist_ok=True)

    print("=" * 70)
    print(f"Gaia DR3 cluster search around {cfg.cluster_name}")
    print("=" * 70)

    # 1. Data --------------------------------------------------------------
    df = fetch_gaia(cfg)
    n_query = len(df)
    df = df.dropna(subset=["pmra", "pmdec", "parallax", "bp_rp",
                           "phot_g_mean_mag", "ra", "dec"]).reset_index(drop=True)
    print(f"[data] {len(df):,} rows after dropping NaNs "
          f"(from {n_query:,} queried).")

    # 2. Features ----------------------------------------------------------
    X, feature_cols, scaler = build_features(df)
    print(f"[features] standardised feature matrix: {X.shape} "
          f"columns={feature_cols}")

    # 3. Clustering --------------------------------------------------------
    print("[cluster] running HDBSCAN on standardised 5-D features ...")
    labels, clusterer = run_hdbscan(X, cfg)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))
    print(f"[cluster] HDBSCAN found {n_clusters} clusters; "
          f"{n_noise:,} points labelled noise "
          f"({100.0 * n_noise / len(labels):.1f}%).")

    print("[embed] computing 2-D UMAP embedding ...")
    emb = run_umap(X, cfg)
    print(f"[embed] UMAP embedding shape: {emb.shape}")

    # 4. Identify + validate the known cluster -----------------------------
    target_label, per_cluster = identify_target_cluster(df, labels, cfg)
    if target_label is None:
        print("[validate] ERROR: no clusters found; cannot validate.")
        return 2
    members = df[labels == target_label].copy()
    stats = robust_stats(members)
    xm = crossmatch_vizier(cfg, stats)

    print("-" * 70)
    print(f"[validate] Recovered cluster label = {target_label}")
    print(f"[validate]   N members        = {stats['n_members']}")
    print(f"[validate]   pmra   (mas/yr)  = {stats['pmra_median']:.3f} "
          f"+/- {stats['pmra_sigma']:.3f}")
    print(f"[validate]   pmdec  (mas/yr)  = {stats['pmdec_median']:.3f} "
          f"+/- {stats['pmdec_sigma']:.3f}")
    print(f"[validate]   parallax (mas)   = {stats['parallax_median']:.3f} "
          f"+/- {stats['parallax_sigma']:.3f}")
    print(f"[validate]   distance (pc)    = {stats['distance_pc']:.1f}")
    print(f"[validate] Cross-match: {xm['method']}")
    print(f"[validate]   matched          = {xm['matched_name']} "
          f"({xm['reference']})")
    print(f"[validate]   lit pmra/pmdec/plx = "
          f"{xm['lit_pmra']:.3f} / {xm['lit_pmdec']:.3f} / "
          f"{xm['lit_parallax']:.3f}")
    print(f"[validate]   delta (obs-lit)  = "
          f"{xm['delta_pmra']:+.3f} / {xm['delta_pmdec']:+.3f} / "
          f"{xm['delta_parallax']:+.3f}")
    print("-" * 70)

    # 5. Figures -----------------------------------------------------------
    plot_sky_pm(df, labels, target_label, cfg)
    plot_cmd(df, labels, target_label, cfg)
    plot_umap(emb, labels, target_label, cfg)

    # 6. Member catalogue --------------------------------------------------
    members_out = members[[
        "source_id", "ra", "dec", "parallax", "pmra", "pmdec",
        "phot_g_mean_mag", "bp_rp"
    ]].copy()
    members_out["cluster_label"] = target_label
    out_csv = os.path.join(cfg.outputs_dir, "candidate_members.csv")
    members_out.to_csv(out_csv, index=False)
    print(f"[output] wrote {len(members_out)} members -> {out_csv}")

    # 7. Machine-readable run summary (used by the write-up) ---------------
    summary = {
        "target": cfg.cluster_name,
        "region": {
            "ra_center": cfg.ra_center,
            "dec_center": cfg.dec_center,
            "radius_deg": cfg.search_radius_deg,
            "parallax_min": cfg.parallax_min,
            "parallax_max": cfg.parallax_max,
        },
        "quality_cuts": {
            "parallax_over_error_min": cfg.parallax_over_error_min,
            "ruwe_max": cfg.ruwe_max,
            "g_mag_max": cfg.g_mag_max,
        },
        "hdbscan": {
            "min_cluster_size": cfg.hdbscan_min_cluster_size,
            "min_samples": cfg.hdbscan_min_samples,
        },
        "n_queried": int(n_query),
        "n_used": int(len(df)),
        "n_clusters": int(n_clusters),
        "n_noise": int(n_noise),
        "target_label": int(target_label),
        "member_stats": stats,
        "crossmatch": xm,
        "all_clusters": {int(k): v for k, v in per_cluster.items()},
    }
    summary_path = os.path.join(cfg.outputs_dir, "run_summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[output] wrote run summary -> {summary_path}")

    print("=" * 70)
    print("DONE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
