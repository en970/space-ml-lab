# Research Summary — What Can Be Done with Space Data + ML?

*A distilled summary of a multi-source survey of the current (2025–2026) literature.*

---

## 1. What is SATURATED (avoid)

These are clichés: done hundreds of times, with public winning solutions, producing no new
knowledge. They read as inexperience:

- ❌ **Star / galaxy / quasar classification (SDSS)** — the archetypal cliché. RF/XGBoost
  reach ~98%, but redshift alone essentially solves it.
- ❌ **Galaxy morphology CNN (Galaxy Zoo / Galaxy10)** — the "MNIST for astronomers". Zoobot
  already did this for 8.67 million galaxies.
- ❌ **Re-implementing AstroNet exoplanet transit detectors (Kepler/TESS)** — the 2018
  paradigm, replicated countless times.
- ❌ **PLAsTiCC supernova / light-curve classification** — winning solutions are on GitHub.
- ❌ **Vanilla strong-lens CNN** — the field has moved to ViTs + real-survey domain
  adaptation, owned by large collaborations.

## 2. Where it is OPEN (opportunity)

- ✅ **Anomaly / novelty discovery (not classification).** The real payoff of LSST/Euclid is
  the *unexpected*. Tools like Astronomaly and AnomalyMatch are young. "Find the rare/weird
  one" is broadly open.
- ✅ **Fresh data (2024–2026).** SPHEREx (launched March 2025, weekly releases, no catalog
  yet), Euclid Q1 (March 2025, real sky), Rubin/LSST DP1 (June 2025, first real data), Gaia
  FPR. ML is not yet saturated here — **being early is an advantage.**
- ✅ **Under-served modalities.** Radio interferometry, **solar / heliophysics & space
  weather**, asteroid/NEO anomalies, spectra (far less mined than optical imagery).
- ✅ **Domain shift / cross-survey transfer, uncertainty quantification, and honest
  benchmarking of foundation models** — all open, valuable niches.

## 3. Methods that actually run on modest compute (by discovery potential)

| Method | Modality | Discovery potential | Compute | Difficulty |
|--------|----------|---------------------|---------|------------|
| **UMAP/t-SNE → HDBSCAN** | Catalog (Gaia) | Very high (proven) | CPU | ★★☆ |
| **Pretrained embedding (Zoobot/AstroCLIP) → isolation forest** | Image/spectrum | High | inference only | ★★☆ |
| **Autoencoder/VAE → latent isolation forest** | Spectrum/light curve | High | GPU (small) | ★★☆ |
| **Astronomaly (active learning)** | Image | Very high | modest | ★★☆ |
| **CNN/YOLO (image)** | Image/spectrogram | Medium (high in a new modality) | GPU | ★☆☆ |
| **BLS (box least squares)** | Light curve | Medium (finds real new transits) | CPU | ★☆☆ |
| **XGBoost/LightGBM** | Catalog | Medium (candidate catalogs) | CPU | ★☆☆ |

**Lesson 1:** Novelty comes from the *representation + an under-mined dataset*, not the
classifier.
**Lesson 2:** In every scaled anomaly study, raw anomaly scores are dominated by *artefacts*;
**active learning / human triage** is what turns "weird" into "scientifically interesting."

## 4. Compute reality

- **Google Colab free:** NVIDIA **T4 (16 GB)**, ~12–13 GB RAM, ~100 GB ephemeral disk, ~90 min
  idle timeout, 12 h max session, ~15–30 GPU-hours/week (not guaranteed).
- **This machine (Apple M2, 16 GB):** PyTorch MPS (Metal) — trains the small P3 CNN in
  ~10 seconds; sufficient for every project here.
- **Fits:** CNNs up to ResNet-50/EfficientNet scale; 1-D CNNs; small/medium transformers;
  autoencoders; all classical/tabular workloads.
- **Does not fit:** foundation-model pretraining from scratch; hundreds of GB of raw radio
  voltage data.
- **Golden rule:** download only what you need (server-side cutouts, ADQL `WHERE` filters);
  cache preprocessed arrays.

## 5. Difficulty ↔ impact by modality

| Modality | Difficulty | Impact | Note |
|----------|-----------|--------|------|
| Catalog (Gaia, exoplanet) | Lowest (CPU) | High | Real discoveries (streams, clusters) on modest compute |
| Light curve (TESS/Kepler) | Easy | Very high | `lightkurve` handles everything |
| Image (galaxy cutout, **solar radio spectrogram**) | Medium | High | Needs GPU; transfer learning shortcuts it |
| Raw radio (FRB/pulsar voltage) | Hardest | High science | Not a beginner/laptop project |

---

*For source URLs and detailed access methods see* [`02-data-sources.md`](02-data-sources.md).
