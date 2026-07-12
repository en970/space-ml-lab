# Recovery of the Open Cluster NGC 2516 in Gaia DR3 by Unsupervised Density-Based Clustering

*space-ml-lab / p1-gaia-star-clusters*

---

## Abstract

We present a fully local, reproducible pipeline that retrieves real astrometric
and photometric data from the *Gaia* Data Release 3 (DR3) catalogue and searches
for stellar over-densities in a five-dimensional kinematic-plus-parallax feature
space using density-based clustering. Applied to a cone of radius $2.0^\circ$
centred on the well studied southern open cluster **NGC 2516**, the pipeline
retrieves $N = 13{,}537$ sources after astrometric quality cuts and identifies
two over-densities with HDBSCAN, assigning $53.6\%$ of the sources to a diffuse
noise (field) component. The dominant compact structure is recovered as a group
of $1{,}618$ candidate members with median proper motion
$(\mu_{\alpha^\ast}, \mu_\delta) = (-4.652 \pm 0.528,\ 11.211 \pm 0.437)$
mas yr$^{-1}$ and median parallax $\varpi = 2.429 \pm 0.050$ mas
(implied distance $411.6$ pc). A positional cross-match against the Hunt &
Reffert (2023) all-sky open-cluster catalogue (VizieR `J/A+A/673/A114`)
identifies this structure as **NGC 2516** at an angular separation of
$0.017^\circ$ ($\approx 1.0'$), with measured-minus-literature residuals of
$(\Delta\mu_{\alpha^\ast}, \Delta\mu_\delta, \Delta\varpi) =
(-0.019,\ -0.014,\ +0.002)$ in mas yr$^{-1}$ and mas — agreement at the level of
a few tens of $\mu$as yr$^{-1}$ in proper motion and a few $\mu$as in parallax.
The recovered members define a single, narrow main sequence in the
colour-magnitude diagram, independently confirming that they constitute a genuine
coeval population rather than a chance kinematic alignment. The results validate
the detector against a known object; the fainter, more diffuse second
over-density is reported as an unvalidated secondary structure.

---

## 1. Introduction

Stars that form together in a gravitationally bound open cluster inherit a common
bulk space motion and lie, to first order, at a common distance. In the space of
observables measured by the *Gaia* mission — sky position
$(\alpha, \delta)$, parallax $\varpi$, and proper motion
$(\mu_{\alpha^\ast}, \mu_\delta)$ — cluster members therefore appear as a compact
concentration, whereas unrelated field stars form a smooth, diffuse background.
This structural contrast makes cluster detection and member identification a
natural application of unsupervised clustering.

Density-based clustering algorithms are particularly well suited to the problem
because (i) the number of clusters is not known a priori, (ii) the field
population must be modelled as noise rather than forced into a cluster, and
(iii) clusters may have arbitrary shapes and differing densities. In this work we
combine **HDBSCAN** — a hierarchical, density-based clustering algorithm — with a
two-dimensional **UMAP** embedding for visualisation, and apply the pipeline to a
region centred on the benchmark open cluster **NGC 2516**. The scientific aim of
this particular run is *validation*: to demonstrate that the pipeline recovers a
known cluster with astrometry consistent with the literature, before the same
machinery is turned to less studied regions in search of genuine candidates.

NGC 2516 is a rich, nearby ($\sim$410 pc), intermediate-age
($\sim$125-140 Myr) southern open cluster. Its large angular extent and clean
kinematic separation from the field make it an ideal test object.

---

## 2. Data

Data were obtained from *Gaia* DR3 (Gaia Collaboration, Vallenari et al. 2023),
table `gaiadr3.gaia_source`, through the official *Gaia* archive Table Access
Protocol (TAP) endpoint using `astroquery.gaia` (Ginsburg et al. 2019) with an
asynchronous ADQL job (`launch_job_async`). The query selects a cone of radius
$2.0^\circ$ centred on
$(\alpha, \delta) = (119.517^\circ,\ -60.753^\circ)$ (J2000, the catalogued
centre of NGC 2516) and applies the following cuts directly in ADQL:

- `parallax_over_error > 5` — retain only sources with well determined parallaxes
  ($\varpi/\sigma_\varpi > 5$);
- `ruwe < 1.4` — reject astrometrically poor solutions and many unresolved
  binaries, where RUWE is the renormalised unit-weight error;
- `phot_g_mean_mag < 18` — impose a magnitude limit for reliable astrometry and
  photometry;
- `parallax BETWEEN 1.0 AND 4.0` mas — bracket the cluster distance
  ($\sim$250-1000 pc) while retaining fore/background field stars for contrast;
- non-null `pmra`, `pmdec`, and `bp_rp`.

The query returns **13,537** sources. The result is cached to
`data/gaia_region.csv` so that subsequent runs do not re-query the archive. All
retrieved astrometric and photometric values are real; none are simulated.

---

## 3. Methods

### 3.1 Feature construction and standardisation

Each source $i$ is represented by the five-dimensional feature vector

$$
\mathbf{x}_i = \big(\mu_{\alpha^\ast,i},\ \mu_{\delta,i},\ \varpi_i,\
\alpha_i,\ \delta_i\big).
$$

Kinematics (proper motion) and distance (parallax) carry the primary
cluster-membership signal; sky position is included at comparable weight because
open-cluster members are also spatially concentrated. Because the features have
heterogeneous units and dynamic ranges, each is standardised to zero mean and
unit variance,

$$
z_{ij} = \frac{x_{ij} - \bar{x}_j}{s_j},
\qquad
\bar{x}_j = \frac{1}{N}\sum_i x_{ij},
\qquad
s_j = \sqrt{\frac{1}{N}\sum_i (x_{ij}-\bar{x}_j)^2},
$$

using `sklearn.preprocessing.StandardScaler`. Standardisation ensures that the
Euclidean distances used by HDBSCAN and UMAP are not dominated by any single axis
(in particular the wide-ranging sky coordinates).

### 3.2 Density-based clustering: HDBSCAN

Clustering is performed on the standardised 5-D features with **HDBSCAN**
(Hierarchical Density-Based Spatial Clustering of Applications with Noise;
Campello, Moulavi & Sander 2013; McInnes, Healy & Astels 2017).

For a chosen neighbourhood size $k$ (`min_samples`), the **core distance** of a
point $a$ is the distance to its $k$-th nearest neighbour,

$$
\mathrm{core}_k(a) = d\big(a,\ N_k(a)\big),
$$

where $N_k(a)$ is the $k$-th nearest neighbour of $a$ and $d(\cdot,\cdot)$ is the
Euclidean distance. HDBSCAN then re-weights all pairwise distances by the
**mutual reachability distance**

$$
d_\mathrm{mreach}(a,b) = \max\big(\mathrm{core}_k(a),\ \mathrm{core}_k(b),\ d(a,b)\big).
$$

This transformation leaves distances within dense regions essentially unchanged
while inflating distances to and between sparse points, so that low-density
points are pushed away from the dense cores. A minimum spanning tree of the
mutual-reachability graph is constructed and used to build a hierarchy of
connected components across all density thresholds. The hierarchy is condensed by
requiring that a surviving cluster contain at least `min_cluster_size` points;
splits that merely shed fewer points are treated as the same cluster losing
members. Finally, a flat clustering is extracted by selecting the set of clusters
that maximises the total **stability** (excess of mass),

$$
S(C) = \sum_{p \in C} \big(\lambda_p - \lambda_{C}\big),
\qquad \lambda = \frac{1}{d_\mathrm{mreach}},
$$

where $\lambda_C$ is the density level at which cluster $C$ appears and
$\lambda_p$ is the level at which point $p$ falls out of $C$. Points not belonging
to any selected cluster are labelled noise (label $-1$).

We use `min_cluster_size = 80`, `min_samples = 20`,
`metric = "euclidean"`, and the excess-of-mass (`eom`) cluster-selection method.

### 3.3 Dimensionality reduction: UMAP

For visualisation and as an alternative view of the feature space, a
two-dimensional embedding is computed with **UMAP** (Uniform Manifold
Approximation and Projection; McInnes, Healy & Melville 2018). UMAP models the
high-dimensional data as a fuzzy topological structure: for each point it builds a
local fuzzy simplicial set from its $k$ nearest neighbours, with membership
strength between points $i$ and $j$ decaying with distance,

$$
p_{j|i} = \exp\!\left(-\frac{\max(0,\ d(x_i,x_j) - \rho_i)}{\sigma_i}\right),
$$

where $\rho_i$ is the distance to $i$'s nearest neighbour and $\sigma_i$ is fixed
by a normalisation over the neighbourhood; the directed memberships are then
symmetrised as $p_{ij} = p_{j|i} + p_{i|j} - p_{j|i}\,p_{i|j}$. A low-dimensional
layout with memberships $q_{ij}$ (a smooth function of the embedded distances) is
optimised to match the high-dimensional structure by minimising the fuzzy-set
cross-entropy

$$
\mathcal{C} = \sum_{i \neq j}
\Big[\, p_{ij}\,\log\frac{p_{ij}}{q_{ij}}
+ (1-p_{ij})\,\log\frac{1-p_{ij}}{1-q_{ij}} \,\Big],
$$

via stochastic gradient descent with attractive forces along edges and repulsive
forces from negative sampling. We use `n_neighbors = 30`, `min_dist = 0.0`, and a
fixed `random_state = 42` for reproducibility. The embedding is used for
visualisation; clustering itself is performed in the standardised physical
feature space, not in the projected coordinates.

### 3.4 Identification and cross-validation

Among the HDBSCAN clusters, the one whose median
$(\mu_{\alpha^\ast}, \mu_\delta, \varpi)$ is closest (in Euclidean distance) to
the NGC 2516 literature value is designated the recovered cluster. Robust
location and scale for each astrometric quantity are computed as the median and
the median absolute deviation scaled to a Gaussian-$\sigma$ estimate,

$$
\hat{\sigma} = 1.4826 \times \operatorname{median}_i\big(\,|x_i - \operatorname{median}(x)|\,\big).
$$

The recovered centroid is cross-matched by sky position against the Hunt &
Reffert (2023) all-sky open-cluster catalogue, retrieved from VizieR
(`J/A+A/673/A114`) with `astroquery.vizier`; the nearest catalogue cluster and
its tabulated proper motion and parallax are reported together with the
measured-minus-literature residuals.

---

## 4. Results

### 4.1 Global clustering outcome

From the $N = 13{,}537$ retrieved sources, HDBSCAN identifies **2 clusters** and
labels **7,258** sources ($53.6\%$) as noise. The large noise fraction is
expected: the field population is diffuse in kinematic-plus-parallax space and is
correctly assigned to the background rather than being forced into clusters.

| Cluster | $N$ | $\mu_{\alpha^\ast}$ (mas yr$^{-1}$) | $\mu_\delta$ (mas yr$^{-1}$) | $\varpi$ (mas) | Distance (pc) |
|--------:|----:|-----------------:|-----------------:|-------------:|-----:|
| 0 (NGC 2516) | 1,618 | $-4.652$ | $11.211$ | $2.429$ | $411.6$ |
| 1 (secondary) | 4,661 | $-4.331$ | $7.637$ | $1.176$ | $\sim$850 |

### 4.2 Recovery and validation of NGC 2516

The dominant compact over-density (cluster 0) comprises **1,618** candidate
members with robust astrometry

$$
\mu_{\alpha^\ast} = -4.652 \pm 0.528~\text{mas yr}^{-1}, \quad
\mu_{\delta} = 11.211 \pm 0.437~\text{mas yr}^{-1},
$$
$$
\varpi = 2.429 \pm 0.050~\text{mas} \;\Longrightarrow\; d = 411.6~\text{pc},
$$

where the quoted uncertainties are the intrinsic MAD-based dispersions of the
member sample (i.e. the physical spread of the cluster, not the error on the
mean). The positional cross-match returns **NGC 2516** from Hunt & Reffert (2023),
at an angular separation of $0.017^\circ$ ($\approx 1.0'$) between the measured
centroid and the catalogue position. The catalogue values and residuals are

| Quantity | Measured | Literature (H&R 2023) | Residual (obs $-$ lit) |
|----------|---------:|----------------------:|-----------------------:|
| $\mu_{\alpha^\ast}$ (mas yr$^{-1}$) | $-4.652$ | $-4.634$ | $-0.019$ |
| $\mu_{\delta}$ (mas yr$^{-1}$) | $11.211$ | $11.226$ | $-0.014$ |
| $\varpi$ (mas) | $2.429$ | $2.427$ | $+0.002$ |

The agreement is excellent: the proper-motion components match at the level of a
few tens of $\mu$as yr$^{-1}$ and the parallax at the level of a few $\mu$as,
far smaller than the intrinsic cluster dispersion. This confirms that the
pipeline recovers the known cluster with astrometry fully consistent with the
literature.

### 4.3 Figures

- **`sky_pm.png`** — proper-motion vector-point diagram, coloured by HDBSCAN
  label. NGC 2516 (cluster 0) forms a tight, compact clump at
  $(\mu_{\alpha^\ast}, \mu_\delta) \approx (-4.7,\ 11.2)$ mas yr$^{-1}$, clearly
  distinct from the diffuse field (grey).
- **`cmd.png`** — apparent colour-magnitude diagram
  ($G$ vs. $G_\mathrm{BP}-G_\mathrm{RP}$). The recovered members (red) trace a
  single, narrow main sequence running continuously from bright, blue stars
  ($G \approx 6$, $G_\mathrm{BP}-G_\mathrm{RP} \approx 0$) to faint, red stars
  ($G \approx 18$, $G_\mathrm{BP}-G_\mathrm{RP} \approx 3$), whereas the field
  (grey) is broadly scattered. A coherent single-sequence CMD is the hallmark of
  a genuine coeval stellar population and provides independent confirmation of
  the kinematic detection.
- **`umap.png`** — two-dimensional UMAP embedding of the standardised 5-D
  features, coloured by HDBSCAN label. NGC 2516 (cluster 0) appears as a dense,
  well-isolated island (UMAP-1 $\gtrsim 6$), spatially separated from the field
  and from the more diffuse secondary structure.

### 4.4 Member catalogue

The 1,618 recovered members are written to `outputs/candidate_members.csv`
(`source_id`, `ra`, `dec`, `parallax`, `pmra`, `pmdec`, `phot_g_mean_mag`,
`bp_rp`, `cluster_label`). A machine-readable summary of all quantities in this
section is stored in `outputs/run_summary.json`.

### 4.5 The secondary over-density

The second HDBSCAN cluster (label 1; 4,661 sources) is a more diffuse
concentration at $(\mu_{\alpha^\ast}, \mu_\delta, \varpi) \approx
(-4.33,\ 7.64,\ 1.18)$ — a larger, more distant ($\sim$850 pc) grouping that
overlaps the field in the UMAP embedding. It is **not** validated as a bona fide
cluster here: it is most plausibly a looser background/disc kinematic
concentration selected within the parallax window, and would require an
independent CMD test and catalogue cross-match before any claim of physical
reality. We report it transparently as an unvalidated secondary structure.

---

## 5. Caveats

- **Recovery, not discovery.** The region was deliberately centred on a catalogued
  cluster; the demonstrated result is *recovery* of a known object, which
  validates the detector but is not a discovery. Genuine candidate searches
  require under-studied regions and systematic cross-matching against existing
  catalogues (Hunt & Reffert 2023).
- **HDBSCAN parameter sensitivity.** The number of clusters and the membership
  lists depend on `min_cluster_size` and `min_samples`; a robust analysis should
  scan a grid of these parameters. The values used here (80, 20) are documented
  and reproducible but not uniquely optimal.
- **Selection effects.** The ADQL quality cuts (parallax S/N $> 5$, RUWE $< 1.4$,
  $G < 18$, $1 < \varpi < 4$ mas) shape and bias the sample against faint,
  distant, and astrometrically difficult members (e.g. unresolved binaries with
  elevated RUWE), and truncate the fainter main sequence at the magnitude limit.
- **Membership contamination.** Density-based membership is purely astrometric;
  field interlopers with similar kinematics can enter the member list, and a few
  outliers are visible off the main sequence in `cmd.png`. The CMD provides an
  independent, photometric consistency check but not a formal membership
  probability.
- **Projection is non-metric.** Distances and apparent cluster sizes in the UMAP
  plane are not physically calibrated; clustering is therefore performed in the
  standardised physical feature space, with UMAP used only for visualisation.
- **Environment note.** In this installation, `import umap` transitively attempts
  to import TensorFlow (via the optional `parametric_umap` sub-module), whose
  native-library preload hangs on this machine. The pipeline neutralises the
  optional import so that the core (non-parametric) UMAP runs normally; this does
  not affect any scientific result.

---

## References

1. Gaia Collaboration, Vallenari, A., et al. (2023). *Gaia Data Release 3.
   Summary of the content and survey properties.* Astronomy & Astrophysics, 674,
   A1. https://doi.org/10.1051/0004-6361/202243940 —
   https://www.cosmos.esa.int/web/gaia/dr3
2. Hunt, E. L., & Reffert, S. (2023). *Improving the open cluster census. II. An
   all-sky cluster catalogue with Gaia DR3.* Astronomy & Astrophysics, 673, A114.
   https://doi.org/10.1051/0004-6361/202346285 (VizieR: `J/A+A/673/A114`)
3. Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-Based
   Clustering Based on Hierarchical Density Estimates.* In: Advances in Knowledge
   Discovery and Data Mining (PAKDD 2013), LNCS 7819, 160-172.
   https://doi.org/10.1007/978-3-642-37456-2_14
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
