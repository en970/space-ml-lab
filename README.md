# space-ml-lab 🛰️

> **📄 Read the reports online (GitHub Pages) → [en970.github.io/space-ml-lab](https://en970.github.io/space-ml-lab/)**
> — formal, illustrated project reports with rendered mathematics and references.
>
> **📕 Or download the full technical report (LaTeX, PDF, 26 pp) → [`reports/space-ml-lab-reports.pdf`](reports/space-ml-lab-reports.pdf)**

A personal research laboratory aimed at making **genuine scientific contributions** using
open space data (NASA/ESA archives, raw stellar data, signals from space).

Guiding principle: not the saturated "classification" projects, but **discovery on
under-mined / fresh data** (anomaly hunting, finding new objects) — with results tied to a
**real publication and an official catalog**. Everything is designed to run on modest
compute (a laptop, or Google Colab's free tier).

---

## 🧭 Core strategy (why this lab is built the way it is)

The clearest conclusion from a survey of the current literature:

> **Classification is saturated; discovery lies in "finding the weird ones."**
> Models that merely label known things (galaxy/star/quasar classification, re-implementing
> AstroNet transit detectors, PLAsTiCC supernova classification…) produce no new knowledge —
> by construction they can only recover *previously known* classes.

The recipe by which young researchers have made recognised contributions (Matteo Paz, 18 →
Regeneron STS \$250k; Franklin Wang, 17 → ISEF + MNRAS; Wolf Cukier, 17 → NASA paper) is
always the same:

> **Pick a large, public, under-mined archive → define a crisp "needle in a haystack" task
> where the standard pipeline is weak → apply an accessible tool (train on synthetic data if
> labels are scarce) → tie the result to a real community / publication pathway (a Research
> Note of the AAS + a Zenodo DOI + an official registry: VSX / TNS / ExoFOP).**

Details: [`docs/01-winning-recipe-and-publishing.md`](docs/01-winning-recipe-and-publishing.md)

---

## 📂 Projects

| # | Project | Data type | Novelty | Compute | Interpretability | Status |
|---|---------|-----------|---------|---------|------------------|--------|
| **P3** | [Solar radio burst detector + space weather](projects/p3-solar-radio-bursts/) | Image (spectrogram) | High | Easy | ⭐⭐⭐ | ✅ **Working model (local, AUC ≈ 0.83)** |
| P1 | [New star clusters / streams in Gaia](projects/p1-gaia-star-clusters/) | Catalog | Medium | Very easy | ⭐⭐⭐ | ✅ **Working — recovered NGC 2516 (1,618 members)** |
| P2 | [Anomaly hunting in spectra (SPHEREx)](projects/p2-spherex-anomaly/) | Spectra | Very high | Medium | ⭐⭐ | ✅ **Working — 3.1× emission-line enrichment (SDSS)** |
| P4 | [TESS "weird star" hunter](projects/p4-tess-weird-stars/) | Light curve | High | Easy | ⭐⭐⭐ | 📄 Plan ready |
| P5 | [TESS monotransit planet search](projects/p5-tess-monotransit/) | Light curve | Medium–high | Easy | ⭐⭐ | 📄 Plan ready |

Each project folder contains a `README.md` describing how to build and run it from scratch.
Projects marked "in progress / working" contain runnable code and real results.

---

## 📚 Documents

- [`docs/00-research-summary.md`](docs/00-research-summary.md) — what is saturated vs. open in ML + space data.
- [`docs/01-winning-recipe-and-publishing.md`](docs/01-winning-recipe-and-publishing.md) — how to make a real contribution; young-innovator case studies; publication pathways.
- [`docs/02-data-sources.md`](docs/02-data-sources.md) — catalog of open data sources with access methods.

---

## 🗂️ Layout

```
space-ml-lab/
├── README.md              ← you are here
├── docs/                  ← research & reference
└── projects/
    ├── p3-solar-radio-bursts/     ← working model
    │   ├── README.md      ← detailed build plan
    │   ├── notebooks/     ← Colab notebook
    │   ├── src/           ← local training + prototype
    │   ├── data/          ← sample data + cached dataset
    │   ├── models/        ← trained weights
    │   ├── outputs/       ← result figures
    │   └── site/          ← formal project website (LaTeX, references)
    ├── p1-gaia-star-clusters/
    ├── p2-spherex-anomaly/
    ├── p4-tess-weird-stars/
    └── p5-tess-monotransit/
```

## ⚙️ Tech stack

`Python 3` · `astropy` / `astroquery` / `lightkurve` · `numpy` · `scikit-learn` ·
`PyTorch` (MPS on Apple Silicon) · `UMAP` + `HDBSCAN` · `matplotlib`. Heavy work (data
download + training) runs on the local machine or Colab; the pipelines are compute-modest by
design.

---

*This lab is the product of a structured research process. The ultimate goal is a
peer-reviewed / DOI-backed scientific contribution suitable for a book and a CV.*
