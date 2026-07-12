# The Winning Recipe + Real Contribution / Publication Pathways

## 1. Real young-innovator case studies (all verified)

| Person | Age | What they did | Data | AI? | Recognition |
|--------|-----|---------------|------|-----|-------------|
| **Matteo Paz** | 18 | Scanned the ~200 TB NEOWISE archive, found **1.5M new variable objects**, single-author AJ paper | NEOWISE (WISE) IR | Yes (Fourier+wavelet ML) | **Regeneron STS 1st — \$250,000**; hired at IPAC |
| **Franklin Wang** | 17 | **6 new near-Earth asteroids**, a CNN trained on synthetic streaks | ZTF images | Yes (CNN) | ISEF Physics 1st + **MNRAS paper** |
| **Wolf Cukier** | 17 | First TESS circumbinary planet, TOI-1338 b | TESS light curves | (human vetting) | **NASA paper co-author**, worldwide press |
| **Thiagarajan & Yalla** | ~17 | ML pipeline for LIGO continuous-wave searches | LIGO open data | Yes | ISEF Physics 1st |
| **Kathryn A. Gray** | 10 | Youngest supernova discoverer (SN 2010lt) | amateur telescope images | No | worldwide press |

## 2. The common recipe

> **① Pick a large, public, *under-mined* archive**
> (TESS, NEOWISE, ZTF, LIGO, Gaia, the Hubble/JWST archive, SPHEREx, e-CALLISTO…) — all
> larger than professional teams can fully mine.
>
> **② Define a crisp "needle in a haystack" task where the standard algorithm is *weak***
> (long-period transits, faint fast streaks, aperiodic variability, unusual spectra…). Value
> concentrates in the edge cases where the automatic pipeline *fails*.
>
> **③ Apply an accessible tool** — either a citizen-science platform or your own ML model
> (if labels are scarce, train on **synthetic data** — exactly what Franklin Wang did).
>
> **④ Tie the result to a real scientific community / publication.** This is the step that
> turns a "cute story" into a "recognised contribution." Co-authorship, or a
> numbered/named object, is the currency of recognition.

## 3. Publication / contribution pathways (solo, no telescope, reachable from a laptop)

Menu ordered by accessibility × prestige:

| Pathway | Solo | Prestige | Peer-reviewed? | Concrete output |
|---------|------|----------|----------------|-----------------|
| **Zenodo/GitHub DOI** (release tool/data/catalog) | Very high | Medium (high if used) | No | DOI'd release |
| **Research Notes of the AAS (RNAAS)** | Very high | Medium-high (ADS-indexed, DOI) | Editor-moderated | ≤1500 words + 1 figure/table, ~72 h to publish, free |
| **Citizen-science co-authorship** (Planet Hunters, Backyard Worlds, Exoplanet Watch, ExoClock) | High | High | Yes | Peer-reviewed author line |
| **Kaggle / NASA Space Apps / hackathon** | High | Medium (medals/awards recognised on a CV) | No | Ranking/award |
| **Submit new candidates to an official registry** (AAVSO **VSX** variable stars, **TNS** transients, **MPC** asteroids, **ExoFOP** planets) | Medium | High (IAU-level record) | Vetted | Official designation/name |
| **arXiv preprint** | Medium (endorsement) | Medium-high | No | Citable preprint |
| **Full peer-reviewed paper** (AJ, PSJ, MNRAS, **JAAVSO**) | Low-medium | Highest | Yes | Paper |

**The sweet spot for a solo project = a chain:** produce a validated catalog/tool → mint a
**Zenodo DOI** → write an **RNAAS note** → submit confirmed new objects to an official
registry (**VSX/TNS/ExoFOP**). Each step is independently a real, CV-worthy output.

## 4. What makes a project "real" (not a demo)

1. **Reproducibility / FAIR** — public repo, persistent DOI, pinned dependencies, a seed, a
   workflow someone else can re-run to the same result.
2. **A concrete released artefact** — a *catalog of new candidates*, a reusable dataset, or an
   installable tool. Not just a notebook with a plot.
3. **A novel method OR a novel result** — a better classifier, a new detection, or a validated
   candidate list where none existed.
4. **Community validation / uptake** — citations, downloads, an accepted registry submission,
   independent confirmation.
5. **Honest scope** — clearly separate "candidate" from "confirmed discovery."

## 5. Ethics / rigour (before claiming anything)

- **Assume false positives dominate.** ML mistakes instrumental artefacts, blended eclipsing
  binaries, and blended background sources for real signal. Vet every candidate against known
  artefacts.
- **Cross-match first.** Check SIMBAD, VizieR, Gaia, the MPC, VSX, TNS — do not "discover" a
  known object, and rule out prior detections.
- **Report candidates as candidates.** Until independent/spectroscopic confirmation, say
  "candidate." A TNS **AT** is not yet an **SN**; a transit signal is not yet a planet.
- **Document the vetting**, publish the false-positive analysis alongside the catalog, and cite
  the source surveys.
