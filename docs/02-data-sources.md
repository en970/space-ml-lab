# Catalog of Open Space-Data Sources

Sources an individual can download and use for ML without institutional access, with access
method + format + beginner-friendliness (1–5).

## Imagery

| Source | Contents | Access | Format | Beginner |
|--------|----------|--------|--------|----------|
| **JWST (MAST)** | Space telescope IR | `astroquery.mast` / AWS `s3://stpubdata/jwst/` (`--no-sign-request`) | FITS | 3/5 |
| **Hubble/HST (MAST)** | 30+ yr imaging/spectra | `astroquery.mast` / Hubble Legacy Archive | FITS | 3/5 |
| **Legacy Surveys (DECaLS)** | Deep optical survey | URL cutout API (JPEG/FITS) — no library needed | JPEG/FITS | **5/5** |
| **SDSS** | Optical survey + spectra | SkyServer / MAST / Legacy viewer | JPEG/FITS | **5/5** |
| **SDO (solar)** | Continuous full-disk Sun | Helioviewer API / JSOC / **SDOML** (AWS, ML-ready .npz) | JP2/FITS/npz | 4/5 |
| **Mars rover raw** | Perseverance/Curiosity | `api.nasa.gov/mars-photos` (JSON→JPG) | JPG/PDS | **5/5** |
| **e-CALLISTO** | **Solar radio spectrograms** | `soleil.i4ds.ch/solarradio/` (direct download) | **FITS image** | 4/5 |

## Light curves / time series

| Source | Contents | Access | Beginner |
|--------|----------|--------|----------|
| **TESS** | Near-all-sky; 2 min/20 s + FFI light curves (QLP, TGLC) | `lightkurve`, MAST, **TIKE** cloud | 4–5/5 |
| **Kepler/K2** | Cleanest light curves; the teaching standard | `lightkurve` | 5/5 |
| **ZTF** | ~5 billion light curves + real-time alerts | IRSA API, `ztfquery`, brokers (ALeRCE/Fink) | 3/5 |
| **ASAS-SN** | ~30M light curves + variable-star DB | Sky Patrol API (CSV) | 4/5 |
| **AAVSO / VSX** | >54M variable observations + a label catalog | data-download / API | 4/5 |
| **Gaia DR3** | ~11.7M epoch-photometry sources + 12.4M labelled variables | `astroquery.gaia` + DataLink | 3/5 |

## Signals / waves

| Source | Contents | Access | Note |
|--------|----------|--------|------|
| **GWOSC** (LIGO/Virgo) | Gravitational-wave strain (O1–O4) | `gwpy` → one line | Best-documented; convert to spectrograms |
| **CHIME/FRB Cat-2 (2025)** | >4500 fast radio bursts (waterfalls + table) | `chime-frb-open-data` pip | Fresh, labelled, tutorials |
| **Breakthrough Listen / SETI** | Raw radio (technosignatures) | seti.berkeley.edu / Kaggle SETI | Kaggle version is an easy entry |
| **Fermi LAT/GBM** | Gamma-ray photons/GRBs | FSSC / `fermipy` | Specialist toolchain |
| **IceCube / Auger** | Neutrino / cosmic ray | data-releases (CSV/JSON) | Tabular, no GPU |

## Catalog / tabular

| Source | Contents | Access | Beginner |
|--------|----------|--------|----------|
| **Gaia DR3** | ~1.8 billion stars: position, parallax, proper motion, photometry, ~33M RVs | `astroquery.gaia` + ADQL | 4/5 |
| **NASA Exoplanet Archive** | 6300+ confirmed planets + KOI/TOI | `astroquery.ipac.nexsci` / TAP | **5/5** |
| **SDSS** | Galaxy/star/quasar + redshift | SkyServer / CasJobs | 4/5 |
| **APOGEE / LAMOST** | Spectroscopic stellar parameters (~0.7M / ~12M) | SAS / VizieR | 3–4/5 |
| **MPC / JPL SBDB** | ~1.4M asteroid orbital elements | JPL Query/CAD API (JSON) | 4/5 |
| **VizieR (CDS)** | ~26,000 published catalogs, one TAP | `astroquery.vizier` | 4/5 |

## Fresh data (2024–2026) — freshness = opportunity

- **SPHEREx** (NASA, March 2025): all-sky NIR spectra, 102 channels, **weekly** releases,
  **source catalogs not yet released** → IRSA (AWS S3 + Python tutorials). *The freshest
  opportunity.*
- **Euclid Q1** (March 2025): 63 deg² of real space imaging + NIR spectra, fully open → ESA
  archive / IRSA / `astroquery.esa.euclid`.
- **Rubin/LSST DP1** (June 2025): first real Rubin data; alert stream public since Feb 2026
  (bulk data requires data rights).
- **Gaia DR4** (2 December 2026): first release of all epoch/time-series data. A "get ready" play.

## Core tools (all `pip install` on Colab or locally)

```
astropy astroquery lightkurve sunpy scikit-learn xgboost umap-learn hdbscan torch
```

- **FITS reading:** `from astropy.io import fits; data = fits.open(f)[0].data` → a NumPy array.
- **Gaia:** `astroquery.gaia` — ADQL via `launch_job_async`, server-side `WHERE` filters.
- **MAST/TESS:** `lightkurve.search_lightcurve(...)` or `astroquery.mast`; for imagery use
  **TESScut** server-side cutouts (the biggest data-volume win).
- **Caching:** the Colab disk is wiped each session → mount **Google Drive**, save
  preprocessed `.npy/.parquet`.
