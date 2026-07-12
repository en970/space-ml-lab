# P5 — TESS Monotransit (Single-Transit) Long-Period Planet Search

**One line:** Catch long-period planets that transit only once in a 27-day TESS sector — which
standard algorithms miss — using a 1-D CNN trained with synthetic transit injection.

- **Data type:** Light curve · **Compute:** Easy · **Novelty:** Medium-high · **Pathway:** ExoFOP

## Science (where is the gap?)
Classic transit search (BLS) assumes **periodicity** — it needs at least two transits. But a
planet whose period exceeds the sector length (27 days) transits only **once** per sector and
is skipped by automatic pipelines. This is exactly where Planet Hunters volunteers make most
of their *by-eye* discoveries. On the ML side it is under-served — a clear gap.

## Method
1. **Positives:** known monotransit events / long-period TOIs (NASA Exoplanet Archive) +
   **synthetic injection:** add analytic transit models (`batman`) to real quiet light curves
   to generate unlimited labelled examples.
2. **Negatives:** quiet curves + typical artefacts (edge jumps, satellites, eclipsing binaries).
3. **Model:** a **1-D CNN** over light-curve windows (a single-transit shape detector).
4. **Scan:** slide over new sectors to flag candidate single transits.
5. **Vet:** depth/duration consistency, absence of a secondary eclipse, neighbour-pixel checks
   (false-positive rejection is critical given TESS's ~21″/pixel blending).

## Output & contribution
- A **candidate catalog** of monotransit planets → submission to **ExoFOP-TESS** + **RNAAS**.

## Risks
- High false-positive rate (a single event carries little information). Strict vetting +
  injection-recovery testing are essential.

## Tech
`lightkurve` · `batman-package` (synthetic transits) · `numpy` · `PyTorch` (1-D CNN) · `scikit-learn`

## First step
Inject a single synthetic transit into a real quiet light curve with `batman` and plot it →
build the injection-recovery harness → then train the CNN.
