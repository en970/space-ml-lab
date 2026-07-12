# P3 — Solar Radio Burst Detector + Space Weather 🌞📡

**One line:** Automatically detect and classify solar radio bursts (Type II/III/IV…) in the
dynamic-spectrum ("waterfall") images of the e-CALLISTO network with deep learning; then, in
a **cross-modal** extension, predict downstream space weather (GOES X-ray flare class /
geomagnetic effect) from the radio image.

> **Status:** ✅ Working first result. A binary burst/quiet CNN trained **locally** on an
> Apple M2 (MPS) reaches **validation AUC ≈ 0.83** in ~10 s (after ~70 s of data download).
> Verified end-to-end. See `outputs/`.

---

## 1. Why this project? (novelty × interpretability balance)

- **Under-served modality:** there are thousands of ML papers on LIGO/FRB data; **ML on
  solar radio is essentially new** — the first CNN/YOLO papers date to 2025–2026. Empty space
  = opportunity.
- **Image-native:** the data are already 2-D spectrograms (frequency × time). No heavy DSP;
  they feed a CNN directly.
- **A concrete, communicable story:** "see a solar storm coming from its radio fingerprint."
  Visually compelling for a website (colourful waterfalls).
- **Free labels:** the e-CALLISTO **burst lists** (date + time + type + station) provide
  supervised labels at no cost.

## 2. Science (only what you need)

When a solar flare/CME occurs, accelerated electrons emit **radio waves**. In a **dynamic
spectrum** (x = time, y = frequency, colour = intensity) these draw characteristic patterns:

- **Type III:** fast frequency drift (seconds), near-vertical stripes from high to low
  frequency. The most common; escaping electron beams.
- **Type II:** slowly drifting bands → the signature of a **CME shock**. **Critical for
  space weather.**
- **Type IV:** broadband continuum → post-CME. Also space-weather related.
- **Type V, VI:** continuum / series accompanying Type III.

Reference taxonomy: the Zurich classification chart
(`soleil.i4ds.ch/solarradio/data/BurstLists/Classification/`).

**Why it matters:** Type II/IV bursts can be an **early radio herald** of a CME heading toward
Earth — with consequences for satellites, GPS, and power grids.

## 3. Data source (verified ✅)

**Spectrograms** (15-minute FITS files, ~400 frequency × 1800 time, `uint8`):
```
http://soleil.i4ds.ch/solarradio/data/2002-20yy_Callisto/YYYY/MM/DD/
  → STATION_YYYYMMDD_HHMMSS_NN.fit.gz
```
Sample file: `data/sample_Australia-ASSA_20240514_020000.fit.gz`

**Labels** (monthly burst lists, plain text):
```
http://soleil.i4ds.ch/solarradio/data/BurstLists/2010-yyyy_Monstein/YYYY/e-CALLISTO_YYYY_MM.txt
```
Format:
```
#Date       Time          Type   Stations
20240501    07:20-07:52   VI     AUSTRIA-UNIGRAZ, GERMANY-DLR, HUMAIN, INDIA-OOTY, ...
20240501    10:47-10:55   III    BIR, GLASGOW, HUMAIN, SWISS-MUHEN, USA-BOSTON, ...
```
Each line: date, time span, burst type, and the stations that saw it. For May 2024 there are
387 burst records; the type distribution is III=229, VI=78, II=22, IV=8, …

**Why 2024–2025?** The Sun was near solar-cycle-25 maximum → many bursts. The **May 2024
(Gannon storm, X8.7 flare)** period is especially rich.

**Licence:** open scientific data; cite e-CALLISTO in any publication.

## 4. How the labelled dataset is built (automatically)

The heart of the recipe — we derive labels from the burst lists:

1. **Positives:** for each `(date, time-span, type, station)` in the burst list, download the
   station's 15-min FITS covering that time. **Because a Type III burst lasts only seconds, we
   CROP a short window (default 180 s) around the burst time** so the burst fills the image.
2. **Negatives (quiet Sun):** random crops from 15-min blocks with *no* listed burst.
3. **Preprocessing (per spectrogram):** convert to `float32`; **background subtraction** (per
   frequency channel, subtract the time-median → removes the receiver's frequency response and
   makes the burst pop); percentile clip + `[0,1]` normalise; resize to 128×128.
4. **Split:** train/val (ideally split by event/station to avoid leakage).
5. **Cache:** save the preprocessed array (`data/dataset.npz`).

## 5. Models (staged)

- **Stage A — binary detection:** "is there a burst?" small CNN. Seconds on M2/T4. ✅ **Done —
  AUC ≈ 0.83.**
- **Stage B — type classification:** III / II / IV / V / VI (+ "quiet"). Class imbalance
  (III dominant) → class weights / focal loss.
- **Stage C — detection + localisation (optional):** box the burst inside the spectrogram
  (YOLO / segmentation).
- **Stage D — cross-modal (the real novelty):** predict **space weather** from the radio
  spectrogram. Label = the contemporaneous NOAA **GOES X-ray** flare class, or the following
  days' **Kp/Dst** index. "Is this radio pattern a storm herald?" A very lightly explored
  angle → RNAAS-worthy.

## 6. Evaluation
- Binary: ROC-AUC, precision/recall (rare class!), confusion matrix.
- **Grad-CAM:** *where* is the model looking? At the actual burst pattern? (interpretability).
- **Injection/recovery:** what fraction of known bursts do we catch?

## 7. Output & contribution (book / CV)
- A preprocessed **labelled e-CALLISTO dataset** (Hugging Face, DOI) — valuable to the community.
- A trained **burst detector** (GitHub + Zenodo DOI).
- An **RNAAS note**: "Deep-learning detection/typing of radio bursts in e-CALLISTO
  spectrograms," or the cross-modal space-weather angle.
- A formal **explanatory website** (`site/`): live spectrogram + model prediction + methodology.

## 8. Risks / caveats
- Inter-station calibration differences, terrestrial RFI → robust preprocessing is essential.
- Burst-list time spans are sometimes a single minute ("00:01-00:01") → tolerance in the crop
  window.
- Class imbalance (III abundant, II rare) → balancing.
- False positives: mistaking RFI for a burst. Include plenty of RFI in the negatives.

## 9. Tech
`astropy` (FITS) · `numpy` · `requests` (download) · `scikit-learn` · `PyTorch` +
`torchvision` (CNN, Grad-CAM) · `matplotlib`.

## 10. How to run

### A) Locally (recommended here — Apple M2 is sufficient)
```bash
cd projects/p3-solar-radio-bursts
python3 src/train_local.py       # downloads data, builds labelled set, trains CNN, saves figures
```
Outputs: `data/dataset.npz`, `models/burst_cnn.pt`, `outputs/results.png`,
`outputs/example_predictions.png`.

### B) Colab
Open `notebooks/solar_radio_burst_detector.ipynb` in Colab (see `notebooks/README.md`). The
notebook downloads data onto Colab's own machine.

### C) Quick local prototype (single sample)
```bash
python3 src/prototype_local.py    # opens the sample FITS, background-subtracts, saves a PNG
```

---

### Roadmap
- [x] Verify data pipeline (download + read FITS)
- [x] Build labelled dataset (positive/negative) with burst-time cropping
- [x] Stage A: binary burst detector (local, AUC ≈ 0.83)
- [ ] Stage B: type classification + Grad-CAM
- [ ] Stage D: cross-modal space weather (GOES/Kp)
- [ ] Candidate catalog + RNAAS + website
