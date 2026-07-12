# Unsupervised Anomaly Detection in Low-Resolution Optical / Near-Infrared Spectra

**A self-supervised autoencoder with Isolation-Forest latent scoring, developed
for SPHEREx-style discovery and demonstrated on SDSS DR17 spectra.**

---

## Abstract

The most scientifically valuable objects in a large spectroscopic survey are, by
definition, those that fit no existing template. We present a compact, fully local
pipeline for *unsupervised* discovery of such objects: a self-supervised
autoencoder learns a 16-dimensional representation of a population of real spectra,
and anomalies are ranked by combining the autoencoder's reconstruction error with
an Isolation Forest computed on the latent embeddings. The method is designed for
SPHEREx (NASA, launched March 2025), whose all-sky near-infrared spectra are a
natural target for representation learning but whose extracted-spectrum catalogues
are not yet public. Because the current SPHEREx public release exposes only
per-band spectral images, and because the Gaia DR3 XP DataLink service proved too
slow to bulk-retrieve at scale, we develop and validate the identical pipeline on
**4,990** genuine SDSS DR17 optical spectra (512 flux samples over 3850–9000 Å) as
a documented stand-in. Without using any labels, the autoencoder latent space
spontaneously organises by object class, and the anomaly ranking is strongly
enriched in extreme-emission-line objects: **96%** of the top-100 anomalies carry
emission-line or broad-line spectral subclasses (starburst / star-forming galaxies
and broad-line quasars), versus **30.9%** in the parent sample — a 3.1× enrichment.
All data are real and no results are fabricated.

## 1. Introduction

Supervised classification can only ever recover the classes it was trained on. For
*discovery* — rare transients, blends, mis-calibrated sources, or genuinely new
spectral types — the interesting objects are precisely those absent from any label
set, so a classifier cannot surface them. Unsupervised anomaly detection takes the
opposite stance: it models the empirical distribution of "typical" spectra and
quantifies deviation from it, and has repeatedly proven productive on spectroscopic
surveys (Baron & Poznanski 2017; Portillo et al. 2020; and recent
variational-autoencoder anomaly searches in DESI, arXiv:2506.17376).

This is especially timely for **SPHEREx**, the all-sky near-infrared
spectrophotometric survey that began science operations in 2025. SPHEREx measures a
low-resolution spectrum (0.75–5 µm, 102 channels) at every point on the sky. Its
source catalogues have not yet been released, so a representation-learning /
anomaly layer built on SPHEREx spectra would operate on essentially untouched
ground. The pipeline described here is built for exactly that setting.

## 2. Data

### 2.1 Intended target and its current accessibility

The intended data source is SPHEREx. As verified in July 2026, the public SPHEREx
release at IRSA is the Quick Release (QR2). Programmatic queries via
`astroquery.ipac.irsa` (VO SIA2, `COLLECTION=spherex_qr2`) return only per-band
**spectral image** Multi-Extension FITS files. For example, a cone search at
$(\alpha,\delta)=(266.0^\circ,-29.0^\circ)$ returns individual images tagged
`SPHEREx-D2` ($1.10$–$1.65\,\mu$m), `SPHEREx-D3` ($1.63$–$2.43\,\mu$m), and so on —
not spectra. No extracted-spectrum catalogue is released; assembling a spectrum
requires forced/aperture spectrophotometry across ~102 wavelength channels over
many overlapping images (IRSA Spectrophotometry Tool / `xcavation` / SPHEREx Source
Discovery Tool). That is not a reliable, self-contained local pipeline in
reasonable effort.

### 2.2 First stand-in tried: Gaia DR3 XP spectra

Gaia DR3 externally-calibrated XP *sampled* spectra (low-resolution
spectrophotometry to ~1 µm) are the closest SPHEREx analogue and were tried first.
They are genuinely retrievable via `astroquery.gaia` DataLink, but the ESA archive
returned XP spectra at roughly **4.7 s per source** in mid-2026 (bulk `COMBINED`
retrieval is not offered on the direct endpoint), i.e. several hours for a few
thousand spectra — not usable at the required scale.

### 2.3 Stand-in actually used: SDSS DR17 optical spectra

We therefore use **SDSS DR17 optical spectra**, which download as compact "lite"
FITS files directly from the SDSS Science Archive Server in parallel
(~0.12 s per spectrum, ≈99.8% success), yielding a few thousand real spectra in
minutes. SDSS is the canonical testbed for exactly this method (Baron & Poznanski
2017; Portillo et al. 2020), giving strong published precedent. It is optical
(3800–9200 Å) rather than near-infrared, but the retrieval, preprocessing,
autoencoder, and anomaly scoring are identical to what would run on SPHEREx
spectra; only the data source differs.

### 2.4 Sample selection and preprocessing

A diverse, reproducible random sample was drawn from `SpecObj` (DR17) requiring
`zWarning = 0`, `snMedian > 5`, `sciencePrimary = 1`, and `plate` in
$[400, 8000]$; a modular-hash `ORDER BY` scatters the selection across plates and
sub-surveys (SDSS-I/II legacy through eBOSS). Each spectrum was resampled by linear
interpolation onto a common grid of **512 points uniform in $\log_{10}\lambda$ over
3850–9000 Å**; spectra not fully covering the grid, or with non-finite or
non-positive mean flux, were dropped. The final cached sample
(`data/spectra.npz`) contains **4,990 spectra**:

| class  | count | fraction |
|--------|-------|----------|
| GALAXY | 2,830 | 56.7% |
| STAR   | 1,500 | 30.1% |
| QSO    | 660   | 13.2% |

spanning redshift $z \in [-0.002, 6.9]$.

## 3. Methods

Let a spectrum be a flux vector $x \in \mathbb{R}^{D}$ with $D = 512$.

### 3.1 Preprocessing

To separate spectral *shape* from brightness, each spectrum is divided by its mean
flux, $\tilde{x} = x / \bar{x}$ with $\bar{x} = \tfrac{1}{D}\sum_j x_j$. Each
wavelength bin is then standardised across the sample,

$$x^{\mathrm{std}}_{ij} = \frac{\tilde{x}_{ij} - \mu_j}{\sigma_j}, \qquad
\mu_j = \tfrac{1}{N}\sum_i \tilde{x}_{ij}, \quad
\sigma_j^2 = \tfrac{1}{N}\sum_i (\tilde{x}_{ij}-\mu_j)^2 .$$

### 3.2 Self-supervised autoencoder

An autoencoder $f_\theta = g \circ h$ compresses each standardised spectrum to a
latent code $z = h(x) \in \mathbb{R}^{d}$ with $d = 16$ and reconstructs
$\hat{x} = g(z)$. It is trained purely self-supervised (no labels) to minimise the
mean-squared reconstruction loss

$$\mathcal{L}(\theta) = \frac{1}{N}\sum_{i=1}^{N}\big\lVert x_i - \hat{x}_i \big\rVert_2^2 .$$

The encoder is $512 \to 256 \to 128 \to 16$ and the decoder its mirror
$16 \to 128 \to 256 \to 512$, with ReLU activations. Optimisation uses Adam
(learning rate $10^{-3}$, weight decay $10^{-5}$) for 200 epochs with batch size
256 on the Apple-MPS backend (a few seconds of wall-clock training). A 90/10
train/validation split is used only to monitor generalisation; all spectra are
scored by the final model. Training converged to a final train MSE of **0.127** and
validation MSE of **0.196** (standardised units).

### 3.3 Anomaly scores

**Reconstruction error.** For each spectrum,

$$e_i = \frac{1}{D}\big\lVert x_i - \hat{x}_i \big\rVert_2^2 .$$

A large $e_i$ means the model — which has learned to compress the *typical*
population — cannot represent this spectrum well; it is an outlier in data space.

**Isolation Forest in latent space.** An Isolation Forest (Liu, Ting & Zhou 2008)
of 300 random trees is fit to the latent embeddings $\{z_i\}$. Each tree
recursively partitions the space with random splits; anomalies are isolated in
fewer splits, i.e. with shorter expected path length $\mathbb{E}[h(z)]$. The
anomaly score is

$$s(z) = 2^{-\,\mathbb{E}[h(z)]\,/\,c(n)}, \qquad
c(n) = 2H(n-1) - \frac{2(n-1)}{n},$$

with $H$ the harmonic number and $c(n)$ the expected path length in a random binary
search tree; $s \to 1$ indicates a strong anomaly.

**Combined ranking.** The two independent signals are converted to robust
median/MAD $z$-scores and summed,

$$Z(v_i) = \frac{v_i - \mathrm{median}(v)}{1.4826\,\mathrm{MAD}(v)}, \qquad
C_i = Z(e_i) + Z\!\big(s(z_i)\big),$$

and sources are ranked by $C_i$ (largest = most anomalous). Using two independent
detectors — one in data space, one in latent space — makes the ranking robust to
the failure modes of either alone.

## 4. Results

- **Sample:** 4,990 real SDSS DR17 spectra, each a 512-dimensional flux vector over
  3850–9000 Å.
- **Representation:** 16-dimensional autoencoder latent space; mean reconstruction
  MSE **0.133** (min 0.003, median 0.099, max 5.29 in standardised units).
- **Anomalies:** the top 2% (**100 sources**) are flagged; the 12 most anomalous
  are plotted in `anomalies.png`.

**Emergent class structure (unsupervised).** In `latent_tsne.png`, a t-SNE
projection of the 16-D latent space is coloured by SDSS class. Although no labels
were used in training, the latent space cleanly separates stars, galaxies, and
quasars into distinct regions — direct evidence that the autoencoder has learned a
physically meaningful representation. The flagged anomalies concentrate in the
sparse, peripheral regions of the embedding (notably the outskirts of the quasar
locus and the galaxy–quasar transition), exactly where an anomaly detector should
place them.

**What the anomalies are.** The ranking is strongly enriched in extreme
emission-line objects. Of the 100 top-ranked anomalies, **68 are galaxies and 32
are quasars, with no ordinary stars**; **96 of 100** carry an emission-line or
broad-line subclass (STARBURST, STARFORMING, BROADLINE, or AGN), compared with
**30.9%** of the full sample — a **3.1× enrichment**. This is physically sensible:
the bulk population is dominated by smooth, absorption/continuum-shaped spectra, so
the objects most unlike the bulk are those with towering [O III], Hα, [O II] and
similar emission lines, or broad quasar lines. `anomalies.png` shows the top 12
(red) against the sample median and 16–84% band (grey); their emission lines rise
many times above the typical continuum and shift redward with redshift, as
expected.

**Figures.**

- `anomalies.png` — the 12 top-ranked anomalies vs the typical population.
- `latent_tsne.png` — t-SNE of the latent space coloured by SDSS class, with the
  top-2% anomalies (red rings) and top-12 (gold stars) highlighted.
- `recon_error_hist.png` — the sharply-peaked reconstruction-error distribution
  with a long high-error tail; the 98th-percentile threshold isolates that tail.

**Top-12 anomalies (by combined score).**

| rank | specobjid | class | subclass | z | recon_err |
|------|-----------|-------|----------|-----|-----------|
| 1 | 1990615282300774400 | GALAXY | STARBURST | 0.064 | 5.29 |
| 2 | 1171034355074623488 | GALAXY | STARBURST | 0.033 | 3.92 |
| 3 | 487676319295891456 | GALAXY | STARBURST | 0.084 | 4.03 |
| 4 | 816408861983401984 | GALAXY | STARBURST | 0.182 | 1.40 |
| 5 | 8722574867868964864 | GALAXY | STARBURST | 0.293 | 1.84 |
| 6 | 2833938795533985792 | GALAXY | STARBURST | 0.132 | 0.78 |
| 7 | 1495263292749277184 | GALAXY | STARFORMING | 0.013 | 1.60 |
| 8 | 749986263209109504 | GALAXY | STARFORMING | 0.049 | 0.85 |
| 9 | 484298619642472448 | GALAXY | STARBURST | 0.027 | 0.82 |
| 10 | 6068865031126407168 | GALAXY | STARBURST | 0.023 | 0.29 |
| 11 | 1109115352874248192 | GALAXY | STARBURST | 0.023 | 0.41 |
| 12 | 2140447652926482432 | QSO | BROADLINE | 0.420 | 0.23 |

The full ranking of all 4,990 sources is in `anomaly_ranking.csv`.

## 5. Caveats

1. **"Anomaly" here means rare, not new.** The top anomalies are recognisably
   extreme-emission-line galaxies and quasars — real, known object types that are
   simply under-represented and spectrally distinctive. On a real discovery survey
   this same behaviour would surface genuine novelties *and* many artefacts; the
   method ranks the unusual, it does not certify novelty.
2. **Most anomalies in a real survey are artefacts.** Flux-calibration residuals,
   blends, sky-subtraction and edge effects dominate the statistical-outlier tail.
   This pipeline is a *triage / ranking* tool.
3. **Human vetting and active learning are required.** Converting a ranked list
   into discoveries needs cross-matching, follow-up, and human inspection; an
   active-learning loop (Baron & Poznanski 2017) is the natural extension.
4. **Stand-in data.** The specific anomalies are SDSS optical objects, not SPHEREx
   near-infrared sources. The results validate the *method*; applying it to SPHEREx
   requires the forced-spectrophotometry extraction step of §2.1.
5. **Normalisation dependence.** The outlier set depends on the chosen
   normalisation; unit-mean + per-bin standardisation emphasises spectral shape,
   while other choices (e.g. unit-L2 norm) would surface partly different sources.

## References

1. Doré, O. et al. (SPHEREx Collaboration). *SPHEREx: An All-Sky Near-Infrared
   Spectral Survey.* NASA/JPL. https://spherex.caltech.edu —
   IRSA archive: https://irsa.ipac.caltech.edu/Missions/spherex.html
2. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest.* Proc. IEEE
   ICDM, 413–422. https://doi.org/10.1109/ICDM.2008.17
3. Portillo, S. K. N., Parejko, J. K., Vergara, J. R., & Connolly, A. J. (2020).
   *Dimensionality Reduction of SDSS Spectra with Variational Autoencoders.*
   AJ 160, 45. https://doi.org/10.3847/1538-3881/ab9644
4. Baron, D., & Poznanski, D. (2017). *The weirdest SDSS galaxies: results from an
   outlier detection algorithm.* MNRAS 465, 4530–4555.
   https://doi.org/10.1093/mnras/stw3021
5. Abdurro'uf et al. (2022). *The Seventeenth Data Release of the Sloan Digital Sky
   Surveys (DR17).* ApJS 259, 35. https://doi.org/10.3847/1538-4365/ac4414
6. van der Maaten, L., & Hinton, G. (2008). *Visualizing Data using t-SNE.* JMLR 9,
   2579–2605.
7. *A search for anomalies in the DESI spectra with variational autoencoders*
   (2025). arXiv:2506.17376. https://arxiv.org/abs/2506.17376
