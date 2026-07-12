# Discovering Star Clusters and Comoving Groups in Gaia DR3 via Unsupervised Clustering (UMAP + HDBSCAN)

## Overview

This project implements a reproducible, fully local pipeline that retrieves real
astrometric and photometric data from the *Gaia* Data Release 3 (DR3) catalogue,
searches a several-degree-wide sky region for stellar over-densities in
kinematic + parallax space using density-based clustering, and validates the
recovered structures against the astronomical literature. The pipeline is
designed around a well studied benchmark open cluster (**NGC 2516**) so that its
ability to recover a *known* object can be demonstrated before any statement is
made about *candidate* over-densities.

The scientific problem is member identification and cluster detection: stars
that formed together in a bound cluster share, to first order, a common space
velocity and distance, and therefore appear as a compact concentration in the
five-dimensional space of proper motion, parallax, and sky position. Field
(non-member) stars form a smooth, diffuse background. Unsupervised clustering is
a natural tool for separating the two.

## Scientific background

*Gaia* measures, for over a billion stars, the five astrometric parameters
$(\alpha, \delta, \varpi, \mu_{\alpha^\ast}, \mu_\delta)$ — right ascension,
declination, parallax, and the two components of proper motion — together with
broad-band photometry ($G$, $G_\mathrm{BP}$, $G_\mathrm{RP}$). Members of an open
cluster are co-located on the sky, lie at a common distance (hence share a
parallax $\varpi \approx 1000/d_\mathrm{pc}$ mas), and move together, producing a
tight clump in the proper-motion vector-point diagram
$(\mu_{\alpha^\ast}, \mu_\delta)$. A genuine cluster is further corroborated by
its colour-magnitude diagram (CMD): members define a single, narrow stellar
sequence (a main sequence plus, for older clusters, a turn-off and giant branch)
consistent with a single age and metallicity, whereas a chance alignment of
field stars produces a broad, structureless scatter.

**NGC 2516** is a rich, nearby (~410 pc) southern open cluster of intermediate
age (~125-140 Myr). Its large angular extent and clean separation from the field
in proper motion and parallax make it an ideal benchmark for verifying a cluster
detection pipeline.

## Data

- **Source:** *Gaia* DR3, table `gaiadr3.gaia_source`, queried through the
  official *Gaia* archive Table Access Protocol (TAP) service via
  `astroquery.gaia` using asynchronous ADQL (`launch_job_async`).
- **Region:** cone of radius 2.0 deg centred on NGC 2516
  ($\alpha = 119.517^\circ$, $\delta = -60.753^\circ$, J2000).
- **Quality cuts (applied in ADQL):**
  - `parallax_over_error > 5` (retain only well determined parallaxes);
  - `ruwe < 1.4` (reject astrometrically poor / unresolved-binary solutions);
  - `phot_g_mean_mag < 18` (magnitude limit for reliable astrometry/photometry);
  - `parallax BETWEEN 1.0 AND 4.0` mas (bracket the cluster distance,
    ~250-1000 pc, while retaining fore/background field stars for contrast);
  - non-null `pmra`, `pmdec`, `bp_rp`.
- **Result:** the query returns **13,537** sources, cached to
  `data/gaia_region.csv` so that re-runs do not re-query the archive.

The retrieved data are real. No astrometric or photometric values are simulated.

## Method

### 1. Feature space and standardisation

Each source is represented by the five-dimensional feature vector

$$\mathbf{x} = (\mu_{\alpha^\ast},\ \mu_\delta,\ \varpi,\ \alpha,\ \delta).$$

Because these quantities have different physical units and dynamic ranges, each
feature is standardised to zero mean and unit variance,

$$z_j = \frac{x_j - \bar{x}_j}{s_j},$$

where $\bar{x}_j$ and $s_j$ are the sample mean and standard deviation of feature
$j$ (`sklearn.preprocessing.StandardScaler`). Standardisation prevents any single
axis (e.g. the wide-ranging sky coordinates) from dominating the Euclidean
distances used downstream.

### 2. Density-based clustering with HDBSCAN

Clustering is performed with **HDBSCAN** (Hierarchical Density-Based Spatial
Clustering of Applications with Noise; Campello, Moulavi & Sander 2013;
McInnes, Healy & Astels 2017) on the standardised 5-D features. HDBSCAN is
well suited to this problem because it (i) does not require the number of
clusters to be specified in advance, (ii) explicitly models a "noise" class for
the diffuse field population, and (iii) recovers clusters of varying density and
non-convex shape.

HDBSCAN defines, for each point $a$, a **core distance** $\mathrm{core}_k(a)$
equal to the distance from $a$ to its $k$-th nearest neighbour
(`min_samples` $= k$). It then re-weights inter-point distances by the
**mutual reachability distance**

$$d_\mathrm{mreach}(a,b) = \max\big(\mathrm{core}_k(a),\ \mathrm{core}_k(b),\ d(a,b)\big),$$

which pushes sparse points apart while leaving dense regions unchanged. A minimum
spanning tree is built on $d_\mathrm{mreach}$, converted into a cluster
hierarchy, and condensed; clusters are then selected to maximise **stability**
(persistence over a range of density thresholds) via the excess-of-mass (EOM)
criterion. Points not assigned to any stable cluster are labelled noise
($\text{label} = -1$).

Key hyper-parameters: `min_cluster_size = 80` (smallest admissible cluster) and
`min_samples = 20` (controls how conservative the noise assignment is).

### 3. Dimensionality reduction with UMAP

For visualisation and as an alternative clustering space, a two-dimensional
embedding of the standardised features is computed with **UMAP** (Uniform
Manifold Approximation and Projection; McInnes, Healy & Melville 2018). UMAP
constructs a weighted $k$-nearest-neighbour graph in the high-dimensional space,
interpreting edge weights as fuzzy membership strengths of local neighbourhoods,
and then optimises a low-dimensional layout whose fuzzy topological structure is
as close as possible to the original — minimising the cross-entropy between the
high- and low-dimensional edge-probability sets by attractive/repulsive
(force-directed) updates. Parameters: `n_neighbors = 30`, `min_dist = 0.0`,
`random_state = 42` (deterministic, single-threaded).

### 4. Identification and cross-validation

The HDBSCAN cluster whose median $(\mu_{\alpha^\ast}, \mu_\delta, \varpi)$ lies
closest to the NGC 2516 literature value is designated the recovered cluster. Its
robust centroid (median) and dispersion (median absolute deviation scaled by
1.4826) are computed and cross-matched against the Hunt & Reffert (2023)
open-cluster catalogue through VizieR (`J/A+A/673/A114`). If VizieR is
unreachable, the pipeline falls back to a hard-coded literature reference for
NGC 2516 and still reports the measured-versus-literature agreement.

## How to run

Requirements (installed automatically if missing):

```
pip install astroquery umap-learn hdbscan scikit-learn matplotlib
```

(`astropy`, `numpy`, `pandas` are assumed present.)

```
python3 src/cluster_search_local.py
```

The first run queries the *Gaia* archive (a few seconds to a couple of minutes)
and caches the table to `data/gaia_region.csv`; subsequent runs read the cache.

Note on this installation: `import umap` transitively imports the optional
`parametric_umap` sub-module, which imports TensorFlow, whose native-library
preload hangs indefinitely on this machine. The pipeline neutralises that
optional import in `run_umap` (`sys.modules.setdefault("tensorflow", None)`) so
that the core UMAP runs normally; no configuration change is required. Optionally,
forcing single-threaded numba avoids CPU contention when several JIT-heavy
processes run concurrently:

```
NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/cluster_search_local.py
```

### Outputs

| File | Description |
|------|-------------|
| `data/gaia_region.csv` | Cached raw *Gaia* DR3 query result. |
| `outputs/sky_pm.png` | Proper-motion vector-point diagram, coloured by HDBSCAN label. |
| `outputs/cmd.png` | Colour-magnitude diagram: recovered cluster members vs. the field. |
| `outputs/umap.png` | 2-D UMAP embedding coloured by HDBSCAN label. |
| `outputs/candidate_members.csv` | `source_id`, coordinates, astrometry, photometry, and cluster label for the recovered members. |
| `outputs/run_summary.json` | Machine-readable summary of all numerical results. |

## Results

Running the pipeline on the cached region yields (see `outputs/run_summary.json`
for the authoritative machine-readable values):

- **Sources queried / used:** 13,537.
- **HDBSCAN clusters found:** 2 (excluding noise); 7,258 sources (53.6%) are
  labelled noise (the field population), as expected for a field-dominated
  region.
- **Recovered cluster (NGC 2516):** the compact clump in proper-motion /
  parallax space is recovered as **1,618 candidate members** with median
  astrometry
  $\mu_{\alpha^\ast} = -4.652 \pm 0.528$,
  $\mu_\delta = 11.211 \pm 0.437$ mas yr$^{-1}$,
  $\varpi = 2.429 \pm 0.050$ mas ($d = 411.6$ pc).
- **Validation:** a VizieR cross-match against Hunt & Reffert (2023)
  (`J/A+A/673/A114`) identifies this structure as **NGC 2516** at a separation of
  $0.017^\circ$ ($\approx 1'$), with residuals (measured $-$ literature) of
  $\Delta\mu_{\alpha^\ast} = -0.019$, $\Delta\mu_\delta = -0.014$ mas yr$^{-1}$
  and $\Delta\varpi = +0.002$ mas — agreement at the level of tens of
  $\mu$as yr$^{-1}$ in proper motion and a few $\mu$as in parallax.
- **Colour-magnitude diagram:** the recovered members fall on a single, tight
  main sequence in `cmd.png` (from $G \approx 6$ to $G \approx 18$), confirming
  that they constitute a genuine coeval population rather than a chance kinematic
  alignment.
- **Secondary over-density:** a second, more diffuse cluster (4,661 sources,
  $\varpi \approx 1.18$ mas, $\sim$850 pc) is reported transparently as an
  *unvalidated* background/disc concentration, not a bona fide cluster.

A detailed, paper-style write-up with the exact numbers, figures, and citations
is provided in [`outputs/writeup.md`](outputs/writeup.md).

## Risks and caveats

- **Re-discovery of known clusters.** In a region deliberately centred on a
  catalogued cluster, "detection" is really *recovery*; genuine discovery claims
  require searching under-studied regions and rigorous cross-matching against
  existing catalogues (Hunt & Reffert 2023). This pipeline is a validated
  detector, not (yet) a discovery survey.
- **HDBSCAN parameter sensitivity.** The number and membership of clusters depend
  on `min_cluster_size` and `min_samples`; robust results should be checked
  across a grid of these parameters. The values used here are documented and
  reproducible.
- **Selection effects.** The ADQL quality cuts (parallax S/N, RUWE, magnitude
  limit, parallax window) shape the recovered sample and bias it against faint,
  distant, or astrometrically difficult members (e.g. unresolved binaries).
- **Projection artefacts.** UMAP distances and cluster sizes in the 2-D embedding
  are not metric; the embedding is used for visualisation, with clustering
  performed in the standardised physical feature space.
- **Field contamination.** Even robust members can include interlopers with
  similar kinematics; the CMD provides an independent consistency check.

## References

1. Gaia Collaboration, Vallenari, A., et al. (2023). *Gaia Data Release 3.
   Summary of the content and survey properties.* Astronomy & Astrophysics, 674,
   A1. https://doi.org/10.1051/0004-6361/202243940 —
   https://www.cosmos.esa.int/web/gaia/dr3
2. Hunt, E. L., & Reffert, S. (2023). *Improving the open cluster census. II. An
   all-sky cluster catalogue with Gaia DR3.* Astronomy & Astrophysics, 673, A114.
   https://doi.org/10.1051/0004-6361/202346285
3. Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-Based
   Clustering Based on Hierarchical Density Estimates.* PAKDD 2013, LNCS 7819,
   160-172. https://doi.org/10.1007/978-3-642-37456-2_14
4. McInnes, L., Healy, J., & Astels, S. (2017). *hdbscan: Hierarchical density
   based clustering.* Journal of Open Source Software, 2(11), 205.
   https://doi.org/10.21105/joss.00205
5. McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform Manifold
   Approximation and Projection for Dimension Reduction.* arXiv:1802.03426.
   https://arxiv.org/abs/1802.03426
6. Ginsburg, A., Sipőcz, B. M., Brasseur, C. E., et al. (2019). *astroquery: An
   Astronomical Web-querying Package in Python.* The Astronomical Journal, 157,
   98. https://doi.org/10.3847/1538-3881/aafc33
7. Cantat-Gaudin, T., Anders, F., Castro-Ginard, A., et al. (2020). *Painting a
   portrait of the Galactic disc with its stellar clusters.* Astronomy &
   Astrophysics, 640, A1. https://doi.org/10.1051/0004-6361/202038192
