# Colab Notebook — Usage

**File:** `solar_radio_burst_detector.ipynb`

> Note: this project already trains successfully **locally** (`src/train_local.py`, Apple M2,
> ~10 s). The Colab notebook is provided as an alternative / for machines without a GPU.

## How to open (Colab)
1. https://colab.research.google.com → *File* → *Upload notebook* → upload this `.ipynb`.
   (Alternative: put the notebook on GitHub and open it via *File → Open → GitHub*.)
2. *Runtime* → *Change runtime type* → **T4 GPU**.
3. Run the cells top to bottom (Shift+Enter).

The pipeline is verified: data download + burst-list parsing + FITS reading + preprocessing
were tested end-to-end.

---

## ❓ "How does the data get to Colab?" — 3 options

Colab is a cloud machine with its own fast internet. **You do not need to transfer large files
from your computer** — the cleanest option is to have the notebook download the data onto
Colab itself.

### Option A — the notebook downloads the data itself (what this notebook does) ✅ recommended
It pulls FITS files directly from the e-CALLISTO server into Colab via `requests`. Zero setup,
always current. Files are small (~200 KB), so a few hundred take minutes.

### Option B — prepare locally → upload to Drive → mount in Colab
For a fixed, curated dataset: download and preprocess locally, save as `.npz`, put it on Google
Drive, then in Colab:
```python
from google.colab import drive; drive.mount('/content/drive')
d = np.load('/content/drive/MyDrive/ecallisto_dataset.npz'); X, y = d['X'], d['y']
```
The notebook has a ready (commented) cell for this.

### Option C — GitHub repo → Colab clones (best for CV / reproducibility)
Put data + code in a GitHub repo and `!git clone ...` in Colab. Use this at the
publication/DOI stage (Zenodo mints a DOI from the repo).

## Scaling up
In the notebook's **Settings** cell, increase `DATES`, `STATIONS`, `MAX_POS/MAX_NEG`, and
`IMG_SIZE` for a larger / stronger training run.
