# P2 — Unsupervised Anomaly Detection in Optical / Near-Infrared Spectra

*Surfacing the unusual: a self-supervised autoencoder + Isolation Forest pipeline
for discovery in low-resolution spectroscopic surveys.*

---

## 1. Overview

This project builds a complete, locally-runnable pipeline that (a) learns a
low-dimensional representation of many real spectra with a self-supervised
autoencoder, (b) ranks the most anomalous spectra by combining reconstruction error
with an Isolation Forest in the latent space, and (c) displays the top-ranked
anomalies against the typical spectral population. Everything runs on a laptop
(developed on an Apple M2, PyTorch/MPS) in a few minutes.

**Headline result.** On 4,990 real SDSS DR17 spectra, the autoencoder latent space
spontaneously separates stars, galaxies, and quasars *without any labels*, and the
anomaly ranking is 3.1× enriched in extreme-emission-line objects: 96% of the
top-100 anomalies are starburst / star-forming galaxies or broad-line quasars
(vs 30.9% of the parent sample).

## 2. Scientific background

**Why anomaly detection rather than classification for discovery.**
Supervised classifiers can only recognise categories that were labelled in advance;
by construction they cannot flag an object that belongs to no known class. The most
scientifically interesting objects in a large survey — rare transients,
mis-calibrated or blended sources, genuinely new spectral types — are exactly those
absent from the training labels. Unsupervised anomaly detection inverts the
problem: it learns what "typical" looks like from the data themselves and then
quantifies *deviation from typicality*, making it the natural first pass for
discovery in a fresh survey (Baron & Poznanski 2017; Portillo et al. 2020).

**The SPHEREx freshness rationale.**
SPHEREx (Spectro-Photometer for the History of the Universe, Epoch of Reionization,
and Ices Explorer; NASA/JPL) launched in March 2025 and produces all-sky
*low-resolution near-infrared spectra* (0.75–5 µm, 102 spectral channels per
pixel). Because its source catalogues are not yet publicly released, whoever first
builds a representation-learning / anomaly layer on SPHEREx spectra works on
essentially untouched ground. That motivates the method here.

## 3. Data status (honest)

**Intended target:** SPHEREx all-sky NIR spectra.

**Attempt 1 — SPHEREx (verified July 2026).** The public SPHEREx release at IRSA is
the Quick Release (QR2). Programmatic access (`astroquery.ipac.irsa`, SIA2,
`COLLECTION=spherex_qr2`) returns only per-band **spectral image** Multi-Extension
FITS files — a single sky position returns individual images tagged `SPHEREx-D2`
(1.10–1.65 µm), `SPHEREx-D3` (1.63–2.43 µm), etc. There is **no released
extracted-spectrum catalogue**. Reconstructing a spectrum requires forced/aperture
spectrophotometry across ~102 wavelength channels over many overlapping images
(IRSA Spectrophotometry Tool / `xcavation` / SPHEREx Source Discovery Tool) — not a
reliable, self-contained local pipeline in reasonable effort.

**Attempt 2 — Gaia DR3 XP spectra.** These low-resolution spectrophotometric
spectra (to ~1 µm) are the closest SPHEREx analogue and *are* retrievable via
`astroquery.gaia` DataLink, but the ESA archive returned them at ~4.7 s per source
in mid-2026 (no bulk combined product on the direct endpoint) — hours for a few
thousand spectra, so not usable at the required scale.

**Used — SDSS DR17 optical spectra.** We therefore use SDSS DR17 optical spectra as
a documented, scientifically legitimate stand-in. Compact "lite" FITS files
download directly from the SDSS Science Archive Server in parallel
(~0.12 s per spectrum, ~99.8% success), giving a few thousand real spectra in
minutes. SDSS is the canonical testbed for exactly this method (Baron & Poznanski
2017; Portillo et al. 2020). It is optical (3800–9200 Å) rather than NIR, but the
retrieval, preprocessing, model, and scoring are **identical to what one would run
on SPHEREx spectra**; only the data source differs. This honest substitution is
standard practice for methods development ahead of a catalogue release.

The assembled flux matrix is cached to `data/spectra.npz` (4,990 spectra × 512
wavelength bins over 3850–9000 Å; 56.7% galaxies, 30.1% stars, 13.2% quasars).

## 4. Method

Let a spectrum be a flux vector $x \in \mathbb{R}^{D}$ ($D = 512$).

1. **Normalisation.** Each spectrum is divided by its mean flux to isolate spectral
   *shape* from brightness, then each wavelength bin is standardised (zero mean,
   unit variance) across the sample.

2. **Autoencoder (self-supervised).** A fully-connected autoencoder
   $f_\theta = g \circ h$ maps $x \mapsto z = h(x) \in \mathbb{R}^{d}$ ($d = 16$)
   and back to $\hat{x} = g(z)$, trained to minimise the reconstruction loss

   $$\mathcal{L}(\theta) = \frac{1}{N}\sum_{i=1}^{N}\lVert x_i - \hat{x}_i \rVert_2^2 .$$

   Encoder/decoder: $512 \to 256 \to 128 \to 16 \to 128 \to 256 \to 512$ with ReLU
   activations (Adam, 200 epochs, MPS device).

3. **Anomaly scores.**
   - *Reconstruction error* $e_i = \frac{1}{D}\lVert x_i - \hat{x}_i \rVert_2^2$.
     A spectrum the model cannot reconstruct is, by construction, unlike the bulk
     of the training data.
   - *Isolation Forest* (Liu, Ting & Zhou 2008) is fit on the latent embeddings
     $\{z_i\}$. Its score derives from the mean path length $h(z)$ to isolate a
     point across an ensemble of random trees, $s(z) = 2^{-\mathbb{E}[h(z)]/c(n)}$;
     points isolated with short paths are anomalous.

4. **Combined ranking.** The two independent signals are converted to robust
   (median/MAD) z-scores and summed; sources are ranked by the combined score.

## 5. Outputs

Running the pipeline produces, in `outputs/`:

- `anomalies.png` — grid of the 12 top anomalous spectra (red) overplotted on the
  sample median and 16–84% band (grey).
- `latent_tsne.png` — 2-D t-SNE of the autoencoder latent space coloured by SDSS
  class, with the top-2% anomalies and the plotted top-12 highlighted. (t-SNE is
  used in place of UMAP because the local numba/UMAP build is pathologically slow;
  the pipeline falls back to PCA if t-SNE is unavailable.)
- `recon_error_hist.png` — reconstruction-error distribution with the 98th
  percentile threshold.
- `anomaly_ranking.csv` — full ranking: `rank, specobjid, plate, mjd, fiberid, ra,
  dec, redshift, class, subclass, recon_error, iforest_score, z_recon, z_iforest,
  combined_score`.

See `outputs/writeup.md` for the paper-style write-up with results and figures.
`data/` also caches the trained model (`autoencoder.pt`) and scores
(`scores.npz`).

## 6. How to run

```bash
# Dependencies (torch, astropy already present):
pip install astroquery scikit-learn matplotlib   # umap-learn optional (unused; t-SNE via scikit-learn)

# 1) Build (and cache) the real spectra matrix from the SDSS archive:
python src/fetch_sdss.py             # writes data/spectra.npz

# 2) Train the autoencoder, score anomalies, and emit figures + CSV:
python src/anomaly_detect_local.py   # writes outputs/*
```

The main script builds the cache automatically if `data/spectra.npz` is missing, so
step 2 alone suffices from a clean checkout (given network access to the SDSS
archive).

## 7. Results

- **4,990** real SDSS DR17 spectra (2,830 galaxies, 1,500 stars, 660 quasars),
  512-dim flux vectors over 3850–9000 Å.
- 16-dimensional latent space; mean reconstruction MSE **0.133** (final train/val
  MSE 0.127 / 0.196).
- Top 2% = **100** flagged anomalies. The autoencoder latent space separates STAR /
  GALAXY / QSO with no labels used (see `latent_tsne.png`).
- The top-100 anomalies are **68 galaxies + 32 quasars, no stars**, and **96%**
  carry emission-line / broad-line subclasses vs **30.9%** of the parent sample
  (3.1× enrichment). The top-ranked spectra show towering [O III]/Hα/[O II] or
  broad quasar emission lines far above the typical continuum (see `anomalies.png`).

## 8. Caveats

- **"Anomaly" means rare, not new.** Here the top anomalies are recognisable
  extreme-emission-line galaxies and quasars — real, known, spectrally distinctive
  object types. The method ranks the unusual; it does not certify novelty.
- **Most anomalies in a real survey are artefacts** (calibration residuals, blends,
  sky-subtraction, edge effects). This is a *ranking / triage* tool, not a
  discovery certificate.
- **Human vetting / active learning is essential.** Turning ranked anomalies into
  discoveries requires cross-matching, follow-up, and human inspection; an
  active-learning loop (Baron & Poznanski 2017) is the natural next step.
- **Stand-in data.** Results characterise the *method*; the specific anomalies are
  SDSS optical objects, not SPHEREx sources. Porting to SPHEREx requires the forced
  spectrophotometry step described in §3.
- The reconstruction metric depends on the chosen normalisation; alternative
  normalisations surface partially different outliers.

## 9. References

1. Doré, O. et al. (SPHEREx Collaboration), *SPHEREx: An All-Sky Near-Infrared
   Spectral Survey*, NASA/JPL. https://spherex.caltech.edu ;
   IRSA SPHEREx archive: https://irsa.ipac.caltech.edu/Missions/spherex.html
2. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008), *Isolation Forest*, IEEE ICDM,
   pp. 413–422. doi:10.1109/ICDM.2008.17
3. Portillo, S. K. N., Parejko, J. K., Vergara, J. R., & Connolly, A. J. (2020),
   *Dimensionality Reduction of SDSS Spectra with Variational Autoencoders*,
   AJ 160, 45. doi:10.3847/1538-3881/ab9644
4. Baron, D., & Poznanski, D. (2017), *The weirdest SDSS galaxies: results from an
   outlier detection algorithm*, MNRAS 465, 4530. doi:10.1093/mnras/stw3021
5. Abdurro'uf et al. (2022), *The Seventeenth Data Release of the Sloan Digital Sky
   Surveys (DR17)*, ApJS 259, 35. doi:10.3847/1538-4365/ac4414
6. van der Maaten, L., & Hinton, G. (2008), *Visualizing Data using t-SNE*,
   JMLR 9, 2579–2605.
7. A VAE-based anomaly search in DESI spectra (2025), arXiv:2506.17376 —
   autoencoder anomaly-detection precedent for spectroscopic surveys.
