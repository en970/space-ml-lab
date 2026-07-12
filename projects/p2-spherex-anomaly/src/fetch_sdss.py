"""
fetch_sdss.py
=============
Retrieve a diverse sample of real SDSS DR17 optical spectra, resample each onto a
common wavelength grid, and cache the resulting flux matrix in
``data/spectra.npz``.

Why SDSS (honest data-source rationale)
--------------------------------------
This project targets unsupervised anomaly detection in SPHEREx (NASA, launched
March 2025) all-sky near-infrared spectra. Two access attempts were made before
falling back:

1. **SPHEREx (intended target).** The current public release (Quick Release, QR2)
   is reachable via IRSA SIA2 (``astroquery.ipac.irsa``, ``COLLECTION=spherex_qr2``)
   but exposes only per-band *spectral image* MEF FITS -- no extracted-spectrum
   catalogue. Building spectra requires forced spectrophotometry across ~102
   channels over many images; not a reliable self-contained local pipeline.

2. **Gaia DR3 XP spectra (first stand-in tried).** Genuinely SPHEREx-like
   (low-resolution spectrophotometry to ~1 micron), but the ESA DataLink service
   returned XP spectra at ~4.7 s per source in mid-2026 -- i.e. hours for a few
   thousand spectra -- so it was not usable at the required scale.

3. **SDSS DR17 optical spectra (used).** Downloaded as compact "lite" FITS files
   directly from the SDSS SAS in parallel (~0.12 s per spectrum), SDSS provides a
   few thousand real spectra in minutes. SDSS is the canonical testbed for exactly
   this method (Baron & Poznanski 2017; Portillo et al. 2020), giving strong
   published precedent. It is optical (3800-9200 A) rather than NIR, but the
   retrieval, preprocessing, autoencoder, and anomaly scoring are identical to
   what would run on SPHEREx spectra; only the data source differs.

Reference: Abdurro'uf et al. 2022, ApJS 259, 35 (SDSS DR17).
"""

from __future__ import annotations

import io
import os
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CACHE_PATH = os.path.join(DATA_DIR, "spectra.npz")

# --- Sample & grid parameters ---------------------------------------------
N_QUERY = 5000                 # spectra to request (some drop in QA / resampling)
PLATE_MIN, PLATE_MAX = 400, 8000
SN_MIN = 5.0                   # minimum median S/N
LAMBDA_MIN, LAMBDA_MAX = 3850.0, 9000.0   # common grid limits [Angstrom]
N_GRID = 512                   # length of the resampled flux vector
N_WORKERS = 12
SAS_BASE = "https://dr17.sdss.org/sas/dr17"

# Common wavelength grid: uniform in log10(lambda) (SDSS-native sampling).
GRID_LOGLAM = np.linspace(np.log10(LAMBDA_MIN), np.log10(LAMBDA_MAX), N_GRID)
GRID_LAMBDA = 10.0 ** GRID_LOGLAM


def query_sample():
    """Return an astropy Table of a diverse, reproducible random SDSS sample.

    The modular-hash ORDER BY scatters the selection across plates/fibres (hence
    across object classes and sub-surveys) without the cost of ``ORDER BY
    NEWID()``, and is deterministic for reproducibility."""
    from astroquery.sdss import SDSS
    sql = f"""
    SELECT TOP {N_QUERY}
        specObjID, plate, mjd, fiberID, run2d, class, subclass, z, ra, dec, snMedian
    FROM SpecObj
    WHERE zWarning = 0 AND snMedian > {SN_MIN}
      AND targetType = 'SCIENCE' AND sciencePrimary = 1
      AND plate BETWEEN {PLATE_MIN} AND {PLATE_MAX}
    ORDER BY (fiberID * 1000 + plate) % 9973
    """
    print(f"[fetch] Querying SDSS DR17 SpecObj for up to {N_QUERY} spectra ...", flush=True)
    tab = SDSS.query_sql(sql, data_release=17)
    print(f"[fetch] SDSS returned {len(tab)} rows.", flush=True)
    return tab


def _spec_url(run2d, plate, mjd, fiber, lite=True):
    run2d = str(run2d).strip()
    sub = "sdss" if run2d.isdigit() else "eboss"
    kind = "lite" if lite else "full"
    return (f"{SAS_BASE}/{sub}/spectro/redux/{run2d}/spectra/{kind}/"
            f"{int(plate):04d}/spec-{int(plate):04d}-{int(mjd):05d}-{int(fiber):04d}.fits")


def _resample(loglam, flux):
    """Interpolate one spectrum onto the common log-lambda grid. Returns None if
    the spectrum does not fully cover the grid (avoids edge extrapolation)."""
    if loglam[0] > GRID_LOGLAM[0] or loglam[-1] < GRID_LOGLAM[-1]:
        return None
    return np.interp(GRID_LOGLAM, loglam, flux).astype(np.float32)


def _fetch_one(row, session):
    from astropy.io import fits
    for lite in (True, False):
        url = _spec_url(row["run2d"], row["plate"], row["mjd"], row["fiberID"], lite=lite)
        try:
            resp = session.get(url, timeout=40)
            if resp.status_code != 200:
                continue
            with fits.open(io.BytesIO(resp.content)) as hd:
                d = hd[1].data
                loglam = np.asarray(d["loglam"], dtype=np.float64)
                flux = np.asarray(d["flux"], dtype=np.float64)
            grid = _resample(loglam, flux)
            if grid is None or not np.isfinite(grid).all():
                return None
            return grid
        except Exception:
            continue
    return None


def retrieve_spectra(tab):
    """Download and resample all spectra in parallel. Returns (flux_matrix, mask)
    where mask marks the rows successfully retrieved."""
    import requests
    session = requests.Session()
    session.headers.update({"User-Agent": "space-ml-lab/anomaly (research)"})

    rows = list(tab)
    n = len(rows)
    results = [None] * n
    done = 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(_fetch_one, rows[i], session): i for i in range(n)}
        for fut in futs:
            pass
        # collect as they complete
        from concurrent.futures import as_completed
        for fut in as_completed(list(futs.keys())):
            i = futs[fut]
            results[i] = fut.result()
            done += 1
            if done % 500 == 0:
                ok = sum(r is not None for r in results)
                print(f"[fetch]   downloaded {done}/{n} (usable so far: {ok})", flush=True)

    mask = np.array([r is not None for r in results])
    flux = np.vstack([r for r in results if r is not None])
    print(f"[fetch] Retrieved+resampled {int(mask.sum())}/{n} spectra "
          f"(dropped {int((~mask).sum())} failed/short).", flush=True)
    return flux, mask


def build_spectra_cache(force: bool = False) -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(CACHE_PATH) and not force:
        print(f"[fetch] Cache already exists: {CACHE_PATH}", flush=True)
        return CACHE_PATH

    tab = query_sample()
    flux, mask = retrieve_spectra(tab)
    tab = tab[mask]

    # Final quality mask: positive mean flux (drop noise-dominated / bad spectra).
    posmean = flux.mean(axis=1) > 0
    print(f"[fetch] Positive-mean-flux mask keeps {int(posmean.sum())}/{len(posmean)}.",
          flush=True)
    flux = flux[posmean]
    tab = tab[posmean]

    np.savez_compressed(
        CACHE_PATH,
        wavelength_ang=GRID_LAMBDA.astype(np.float32),
        flux=flux.astype(np.float32),
        specobjid=np.asarray(tab["specObjID"], dtype=np.int64),
        plate=np.asarray(tab["plate"], dtype=np.int32),
        mjd=np.asarray(tab["mjd"], dtype=np.int32),
        fiberid=np.asarray(tab["fiberID"], dtype=np.int32),
        ra=np.asarray(tab["ra"], dtype=np.float64),
        dec=np.asarray(tab["dec"], dtype=np.float64),
        z=np.asarray(tab["z"], dtype=np.float32),
        obj_class=np.asarray([str(x) for x in tab["class"]]),
        subclass=np.asarray([str(x) for x in tab["subclass"]]),
        snmedian=np.asarray(tab["snMedian"], dtype=np.float32),
        data_source="SDSS DR17 optical spectra",
    )
    print(f"[fetch] Wrote {CACHE_PATH}: {flux.shape[0]} spectra x {flux.shape[1]} "
          f"wavelengths ({LAMBDA_MIN:.0f}-{LAMBDA_MAX:.0f} A).", flush=True)
    return CACHE_PATH


if __name__ == "__main__":
    build_spectra_cache()
