"""
P3 - Solar Radio Burst Detector | LOCAL TRAINING (Apple M2 / MPS)
================================================================
Downloads e-CALLISTO data, auto-labels it from the burst lists, trains a
small CNN (burst vs quiet) and saves result figures. No Colab needed - runs
in minutes on this machine.

Key idea: a Type III burst lasts only seconds inside a 15-min file, so we
CROP a short window around the burst time (from the burst list) instead of
feeding the whole 15-min spectrogram. This makes the burst fill the image.

Usage:  python3 src/egit_yerel.py
Output: data/dataset.npz, models/burst_cnn.pt, outputs/*.png
"""
import os, re, io, gzip, random, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import requests
from astropy.io import fits
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------- Settings ----------------------------
YEAR, MONTH = 2024, 5
DATES = ["2024-05-14", "2024-05-15", "2024-05-16"]   # solar-storm period
STATIONS = ["Australia-ASSA", "GERMANY-DLR", "HUMAIN", "INDIA-GAURI",
            "SWISS-Landschlacht", "ALASKA-COHOE", "GLASGOW", "USA-BOSTON",
            "MEXICO-LANCE", "ALASKA-HAARP"]
MAX_POS, MAX_NEG = 400, 400
WIN_SEC  = 180        # crop window width in seconds around the burst
IMG_SIZE = 128
EPOCHS   = 15
WORKERS  = 12
SEED     = 0
# -------------------------------------------------------------------

random.seed(SEED); np.random.seed(SEED)
HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
for d in ["data", "models", "outputs"]:
    os.makedirs(os.path.join(PROJ, d), exist_ok=True)
BASE_DATA  = "http://soleil.i4ds.ch/solarradio/data/2002-20yy_Callisto"
BASE_BURST = "http://soleil.i4ds.ch/solarradio/data/BurstLists/2010-yyyy_Monstein"
SESSION = requests.Session()


def hhmm(s): h, m = s.split(":"); return int(h)*3600 + int(m)*60

def get_burst_list(y, mo):
    # Download and parse the monthly burst list -> [{date,t0,t1,type,stations}]
    txt = SESSION.get(f"{BASE_BURST}/{y}/e-CALLISTO_{y}_{mo:02d}.txt", timeout=60).text
    rows = []
    for line in txt.splitlines():
        if not re.match(r"^\d{8}\s", line): continue
        p = re.split(r"\t+", line)
        if len(p) < 4: p = re.split(r"\s{2,}", line)
        if len(p) < 4: continue
        m = re.match(r"(\d{2}:\d{2})-(\d{2}:\d{2})", p[1])
        if not m: continue
        st = [re.sub(r"[()]", "", s).strip() for s in p[3].split(",")]
        st = [s for s in st if len(s) > 2]
        rows.append({"date": p[0], "t0": hhmm(m.group(1)), "t1": hhmm(m.group(2)),
                     "type": p[2].strip(), "stations": st})
    return rows

def list_day_files(ds):
    # 'YYYY-MM-DD' -> {station: [(block_start_sec, url), ...]}
    y, mo, d = ds.split("-")
    try:
        html = SESSION.get(f"{BASE_DATA}/{y}/{mo}/{d}/", timeout=60).text
    except Exception:
        return {}
    idx = {}
    for fn in re.findall(r'href="([^"]+\.fit\.gz)"', html):
        m = re.match(r"(.+)_(\d{8})_(\d{6})_(\d+)\.fit\.gz$", fn)
        if not m: continue
        stn, _, hh, _f = m.groups()
        sec = int(hh[:2])*3600 + int(hh[2:4])*60 + int(hh[4:6])
        idx.setdefault(stn, []).append((sec, f"{BASE_DATA}/{y}/{mo}/{d}/" + fn))
    for s in idx: idx[s].sort()
    return idx

def cover(files, t):
    # return (block_start_sec, url) for the 15-min block containing time t
    for s, u in files:
        if s <= t < s + 900: return (s, u)
    return None

def fetch_crop(url, center_sec):
    # Download -> background subtract (full file) -> crop WIN_SEC around center
    # -> normalize -> resize to IMG_SIZE. center_sec is seconds from block start;
    # if None, a random window is taken (used for quiet/negative samples).
    raw = SESSION.get(url, timeout=60).content
    try: raw = gzip.decompress(raw)
    except OSError: pass
    spec = fits.open(io.BytesIO(raw))[0].data.astype(np.float32)   # (freq, time)
    bg = np.median(spec, axis=1, keepdims=True)
    x = spec - bg                                                  # remove receiver response
    n_cols = x.shape[1]
    dt = 900.0 / n_cols                                            # seconds per column
    half = int((WIN_SEC / dt) / 2)
    if center_sec is None:
        c = random.randint(half, max(half + 1, n_cols - half))
    else:
        c = int(center_sec / dt)
    a = max(0, c - half); b = min(n_cols, c + half)
    if b - a < 8: a, b = 0, n_cols
    crop = x[:, a:b]
    lo, hi = np.percentile(crop, [2, 98])
    crop = np.clip(crop, lo, hi); crop = (crop - lo) / (hi - lo + 1e-9)
    return np.asarray(Image.fromarray((crop * 255).astype(np.uint8))
                      .resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0


def build_dataset():
    cache = os.path.join(PROJ, "data", "dataset.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[cache] Loaded dataset: {d['X'].shape}")
        return d["X"], d["y"]

    print("[1/3] Downloading burst list...")
    bursts = get_burst_list(YEAR, MONTH)
    print(f"      {len(bursts)} burst records.")

    # tasks: url -> (label, center_sec)   (dedup by url)
    tasks = {}
    for ds in DATES:
        files = list_day_files(ds)
        if not files: continue
        key = ds.replace("-", "")
        wins = [(b["t0"], b["t1"]) for b in bursts if b["date"] == key]
        # positives: crop centered on the burst time
        for b in bursts:
            if b["date"] != key: continue
            for st in b["stations"]:
                if st not in STATIONS or st not in files: continue
                cv = cover(files[st], b["t0"])
                if cv and cv[1] not in tasks:
                    tasks[cv[1]] = (1, b["t0"] - cv[0])
        # negatives: random crop from quiet blocks
        cand = []
        for st in STATIONS:
            if st not in files: continue
            for start, u in files[st]:
                if u in tasks: continue
                if any(not (start+900 < w0-300 or start > w1+300) for (w0, w1) in wins):
                    continue
                cand.append(u)
        random.shuffle(cand)
        for u in cand:
            tasks.setdefault(u, (0, None))

    pos = [(u, c) for u, (l, c) in tasks.items() if l == 1][:MAX_POS]
    neg = [(u, c) for u, (l, c) in tasks.items() if l == 0][:MAX_NEG]
    todo = [(u, 1, c) for u, c in pos] + [(u, 0, c) for u, c in neg]
    random.shuffle(todo)
    print(f"[2/3] Downloading {len(todo)} spectrograms (pos={len(pos)}, neg={len(neg)}), "
          f"{WORKERS} parallel...")

    X, y, done = [], [], 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        fut = {ex.submit(fetch_crop, u, c): l for (u, l, c) in todo}
        for f in as_completed(fut):
            try:
                X.append(f.result()); y.append(fut[f])
            except Exception:
                pass
            done += 1
            if done % 50 == 0:
                print(f"      {done}/{len(todo)}  ({time.time()-t0:.0f}s)")

    X = np.array(X, dtype=np.float32)[:, None]; y = np.array(y, dtype=np.int64)
    np.savez_compressed(cache, X=X, y=y)
    print(f"[3/3] Dataset ready: {X.shape} | burst={int(y.sum())} quiet={int((y==0).sum())} "
          f"| {time.time()-t0:.0f}s")
    return X, y


import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),  nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 1))
    def forward(self, x): return self.head(self.f(x).flatten(1)).squeeze(1)


def main():
    X, y = build_dataset()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n[train] device={dev}")

    ds = TensorDataset(torch.tensor(X), torch.tensor(y).float())
    n_val = max(1, int(0.2*len(ds)))
    tr, va = random_split(ds, [len(ds)-n_val, n_val],
                          generator=torch.Generator().manual_seed(SEED))
    tl = DataLoader(tr, batch_size=32, shuffle=True)
    vl = DataLoader(va, batch_size=64)

    model = SmallCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n_pos = float(y.sum()); n_neg = float((y == 0).sum())
    pos_weight = torch.tensor([n_neg / max(1.0, n_pos)]).to(dev)   # handle imbalance
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    hist, best = [], 0.0
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in tl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(); lossf(model(xb), yb).backward(); opt.step()
        model.eval(); ps, ys = [], []
        with torch.no_grad():
            for xb, yb in vl:
                ps.append(torch.sigmoid(model(xb.to(dev))).cpu().numpy()); ys.append(yb.numpy())
        ps, ys = np.concatenate(ps), np.concatenate(ys)
        auc = roc_auc_score(ys, ps) if len(set(ys)) > 1 else float("nan")
        acc = float(((ps > .5) == ys).mean())
        hist.append((acc, auc)); best = max(best, auc)
        print(f"  epoch {ep+1:2d}: val_acc={acc:.3f}  val_AUC={auc:.3f}")
    print(f"[train] done in {time.time()-t0:.1f}s | best AUC={best:.3f}")

    torch.save(model.state_dict(), os.path.join(PROJ, "models", "burst_cnn.pt"))

    print("\n[report]")
    print(classification_report(ys, (ps > .5).astype(int),
                                target_names=["quiet", "burst"], digits=3, zero_division=0))
    cm = confusion_matrix(ys, (ps > .5).astype(int))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].imshow(cm, cmap="Blues")
    ax[0].set_xticks([0,1]); ax[0].set_yticks([0,1])
    ax[0].set_xticklabels(["quiet","burst"]); ax[0].set_yticklabels(["quiet","burst"])
    ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true"); ax[0].set_title("Confusion matrix")
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, cm[i,j], ha="center", va="center",
                       color="white" if cm[i,j] > cm.max()/2 else "black", fontsize=14)
    accs = [h[0] for h in hist]; aucs = [h[1] for h in hist]
    ax[1].plot(range(1,EPOCHS+1), accs, "-o", label="val_acc")
    ax[1].plot(range(1,EPOCHS+1), aucs, "-s", label="val_AUC")
    ax[1].set_xlabel("epoch"); ax[1].set_ylim(0,1.02); ax[1].legend(); ax[1].set_title("Training curve")
    fig.tight_layout(); fig.savefig(os.path.join(PROJ, "outputs", "results.png"), dpi=120)

    xb, yb = next(iter(vl))
    with torch.no_grad():
        pr = torch.sigmoid(model(xb.to(dev))).cpu().numpy()
    n = min(8, len(xb))
    fig2, ax2 = plt.subplots(2, 4, figsize=(15, 7))
    for i in range(n):
        a = ax2[i//4, i%4]
        a.imshow(xb[i,0], aspect="auto", origin="lower", cmap="viridis")
        t = "BURST" if pr[i] > .5 else "quiet"; g = "burst" if yb[i] > .5 else "quiet"
        a.set_title(f"pred: {t} ({pr[i]:.2f}) | true: {g}",
                    color=("green" if (pr[i]>.5)==(yb[i]>.5) else "red"), fontsize=9)
        a.axis("off")
    fig2.tight_layout(); fig2.savefig(os.path.join(PROJ, "outputs", "example_predictions.png"), dpi=110)
    print("\n[OK] Saved: models/burst_cnn.pt, outputs/results.png, outputs/example_predictions.png")


if __name__ == "__main__":
    main()
