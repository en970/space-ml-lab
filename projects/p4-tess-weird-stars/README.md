# P4 — TESS "Weird Star" Hunter

**One line:** Use an autoencoder + isolation forest on TESS light curves to search for
Tabby's-Star-like, aperiodic, unexplained dimmings/behaviour and surface unusual variable
candidates.

- **Data type:** Light curve · **Compute:** Easy · **Novelty:** High · **Interpretability:** High

## Science
~95% of TESS ML is **supervised transit search** (planet / no planet). But real discoveries
often lie in objects that fit *no* class: Tabby's Star (KIC 8462852, irregular deep dimmings),
HD 139139 (the "random transiter"), dippers. **Unsupervised anomaly hunting** on FFI light
curves is far less mined → a genuine chance for an individual to find a truly unclassified
object.

## Method
1. **Fetch:** QLP or TGLC light curves from one TESS sector (MAST HLSP / `lightkurve` /
   `eleanor`), tens of thousands of stars.
2. **Preprocess:** normalise, detrend (`flatten`), fixed length; keep both raw and
   phase-unfolded representations.
3. **Represent:** a 1-D convolutional **autoencoder** compresses each light curve.
4. **Anomaly:** high reconstruction error **+** `IsolationForest` in latent space → the
   weirdest N curves.
5. **Vet:** remove instrumental artefacts / eclipsing binaries / known variables;
   cross-match SIMBAD/VSX.

## Output & contribution
- A **candidate catalog** of unusual variables → submission of new variables to **AAVSO VSX**.
- **Zenodo DOI** + **RNAAS**.

## Risks
- Most anomalies are artefacts (edge effects, satellite crossings, thermal jumps).
- Active learning / visual triage is essential.

## Tech
`lightkurve` / `astroquery` · `numpy` · `PyTorch` (1-D autoencoder) · `scikit-learn` · `matplotlib`

## First step
Start with one sector and a few thousand light curves → train the autoencoder → manually
review the 50 highest-error curves (most will be artefacts — build triage intuition) → scale up.
