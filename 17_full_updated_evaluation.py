# ============================================================
# FULL UPDATED EVALUATION PIPELINE  (FAST + WINDOWS-SAFE)
# ============================================================

import os, sys, time, threading
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import h5py
from math import ceil, log2

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, top_k_accuracy_score

import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# TERMINAL HELPERS  (Windows PowerShell safe)
# ============================================================

def log(msg=""):
    print(msg, flush=True)

def progress_bar(current, total, prefix="", suffix="", width=38):
    filled = int(width * current / total)
    bar    = "█" * filled + "░" * (width - filled)
    pct    = 100.0 * current / total
    sys.stdout.write(f"\r  {prefix} [{bar}] {pct:5.1f}%  {suffix:<28}")
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n"); sys.stdout.flush()

class Spinner:
    """Animated spinner for blocking calls (LogReg, PCA, encode)."""
    FRAMES = ["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"]

    def __init__(self, label):
        self.label   = label
        self._stop   = threading.Event()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._t0     = time.time()

    def _spin(self):
        i = 0
        while not self._stop.is_set():
            elapsed = time.time() - self._t0
            frame   = self.FRAMES[i % len(self.FRAMES)]
            sys.stdout.write(f"\r  {frame} {self.label}  ({elapsed:.0f}s elapsed) ...   ")
            sys.stdout.flush()
            time.sleep(0.12)
            i += 1

    def __enter__(self):
        self._t0 = time.time()
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        elapsed = time.time() - self._t0
        sys.stdout.write(f"\r  ✓ {self.label:<30} {elapsed:.1f}s\n")
        sys.stdout.flush()

# ============================================================
# CONFIG
# ============================================================

SEED              = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR           = "output_updated"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)

HDF5_FILE         = "imagenet_representations.h5"
BUDGETS           = [0.05, 0.10, 0.25, 0.50]
MAX_ITER          = 500
C_REG             = 0.1
AE_EPOCHS         = 50
MINE_EPOCHS       = 100
MINE_CLIP         = 20.0
TOP_K_CLASSES     = 100
SAMPLES_PER_CLASS = 50
TOTAL_STEPS       = len(BUDGETS) * 3

# ============================================================
# LOAD DATA
# ============================================================

log("\n" + "="*60)
log("  STEP 0 — LOADING DATA")
log("="*60)

with h5py.File(HDF5_FILE, "r") as f:
    Z_full      = f["avgpool"][:]
    labels_full = f["labels"][:]

unique, counts   = np.unique(labels_full, return_counts=True)
sorted_classes   = unique[np.argsort(counts)[::-1]]
selected_classes = sorted_classes[:TOP_K_CLASSES]

Z_list, y_list = [], []
for i, c in enumerate(selected_classes):
    idx = np.where(labels_full == c)[0]
    idx = np.random.choice(idx, SAMPLES_PER_CLASS, replace=False)
    Z_list.append(Z_full[idx])
    y_list.append(labels_full[idx])
    progress_bar(i + 1, TOP_K_CLASSES, prefix="Sampling classes")

Z      = np.vstack(Z_list)
labels = np.concatenate(y_list)
Z      = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)

n_samples, d = Z.shape
log(f"  Dataset   : {n_samples} samples | {TOP_K_CLASSES} classes")
log(f"  Dimension : {d} dims")

# Remap original class IDs (e.g. 0-999) to contiguous 0-indexed (0-99)
# Required because torch.eye(TOP_K_CLASSES)[labels] needs labels in [0, 99]
label_map = {orig: idx for idx, orig in enumerate(np.unique(labels))}
labels    = np.array([label_map[l] for l in labels], dtype=np.int64)

# Pre-compute label entropy
_vals, _cnts = np.unique(labels, return_counts=True)
_p  = _cnts / _cnts.sum()
H_Y = float(-np.sum(_p * np.log(_p)))
log(f"  H(Y)      : {H_Y:.4f} nats\n")

# ============================================================
# DECODER  —  lbfgs is ~10x faster than saga for this size
# ============================================================

def evaluate_decoder(Z_rep, labels):
    Xtr, Xte, ytr, yte = train_test_split(
        Z_rep, labels, test_size=0.3,
        stratify=labels, random_state=SEED
    )
    clf = LogisticRegression(
        solver="lbfgs",          # much faster than saga
        max_iter=MAX_ITER,
        C=C_REG,
        n_jobs=1,                # n_jobs=-1 crashes on Windows Python 3.13 (no _posixsubprocess)
        random_state=SEED
    )
    clf.fit(Xtr, ytr)
    probs = clf.predict_proba(Xte)
    ce    = log_loss(yte, probs, labels=clf.classes_)
    top1  = top_k_accuracy_score(yte, probs, k=1)
    top5  = top_k_accuracy_score(yte, probs, k=5)
    return H_Y - ce, top1, top5

# ============================================================
# MINE
# ============================================================

class MINENet(nn.Module):
    def __init__(self, dim, n_classes, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + n_classes, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),          nn.ReLU(),
            nn.Linear(hidden, 1)
        )
    def forward(self, z, y):
        return self.net(torch.cat([z, y], dim=1))

def estimate_mi_mine(Z_rep, labels, tag="MINE"):
    Z_t  = torch.tensor(Z_rep, dtype=torch.float32)
    y_oh = torch.eye(TOP_K_CLASSES)[labels]

    model     = MINENet(Z_rep.shape[1], TOP_K_CLASSES)
    opt       = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MINE_EPOCHS)
    history   = []

    t0 = time.time()
    for ep in range(MINE_EPOCHS):
        y_shuf   = y_oh[torch.randperm(len(y_oh))]
        joint    = model(Z_t, y_oh)
        marginal = model(Z_t, y_shuf)
        mi_est   = (torch.mean(joint)
                    - torch.log(torch.mean(
                        torch.exp(torch.clamp(marginal, max=MINE_CLIP))) + 1e-8))
        (-mi_est).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(); scheduler.step()
        history.append(mi_est.item())

        elapsed = time.time() - t0
        eta     = elapsed / (ep + 1) * (MINE_EPOCHS - ep - 1)
        progress_bar(ep + 1, MINE_EPOCHS,
                     prefix=tag,
                     suffix=f"MI={mi_est.item():+.3f} ETA {eta:.0f}s")

    tail = max(1, int(0.2 * MINE_EPOCHS))
    return float(np.mean(history[-tail:]))

# ============================================================
# AUTOENCODER
# ============================================================

class AutoEncoder(nn.Module):
    def __init__(self, in_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(), nn.Linear(512, latent_dim))
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512), nn.ReLU(), nn.Linear(512, in_dim))
    def forward(self, x):
        return self.decoder(self.encoder(x))

def train_autoencoder(Z, latent_dim, tag="AE"):
    model     = AutoEncoder(d, latent_dim)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=AE_EPOCHS)
    criterion = nn.MSELoss()
    Z_t       = torch.tensor(Z, dtype=torch.float32)

    t0 = time.time()
    for ep in range(AE_EPOCHS):
        loss = criterion(model(Z_t), Z_t)
        loss.backward()
        optimizer.step(); optimizer.zero_grad(); scheduler.step()

        elapsed = time.time() - t0
        eta     = elapsed / (ep + 1) * (AE_EPOCHS - ep - 1)
        progress_bar(ep + 1, AE_EPOCHS,
                     prefix=tag,
                     suffix=f"loss={loss.item():.5f} ETA {eta:.0f}s")

    model.eval()
    with torch.no_grad():
        return model(Z_t).numpy()

# ============================================================
# QUANTUM AMPLITUDE ENCODING
# ============================================================

def quantum_encode_batch(Z_rep):
    norms  = np.linalg.norm(Z_rep, axis=1, keepdims=True)
    Z_norm = Z_rep / (norms + 1e-12)
    dim    = Z_rep.shape[1]
    padded = np.zeros((len(Z_rep), 2 ** ceil(log2(max(dim, 2)))), dtype=np.float32)
    padded[:, :dim] = Z_norm
    return (padded ** 2)[:, :dim]

# ============================================================
# MAIN LOOP
# ============================================================

log("="*60)
log(f"  RUNNING EXPERIMENTS  ({TOTAL_STEPS} combos total)")
log("="*60)

records   = []
t_overall = time.time()
step      = 0

for b_idx, frac in enumerate(BUDGETS):
    k = max(2, int(frac * d))

    log(f"\n{'─'*60}")
    log(f"  BUDGET {b_idx+1}/{len(BUDGETS)}  │  frac={frac:.0%}  │  k={k} dims")
    log(f"{'─'*60}")

    # ── PCA ──────────────────────────────────────────────────
    step += 1
    log(f"\n[{step}/{TOTAL_STEPS}] ► PCA")

    with Spinner("PCA fit + transform"):
        pca       = PCA(n_components=k, random_state=SEED)
        Z_pca_rec = pca.inverse_transform(pca.fit_transform(Z))

    with Spinner("Decoder  (LogReg lbfgs)"):
        mi, acc1, acc5 = evaluate_decoder(Z_pca_rec, labels)
    log(f"    MI={mi:.4f}  Top1={acc1:.4f}  Top5={acc5:.4f}")

    log("  MINE:")
    mi_mine = estimate_mi_mine(Z_pca_rec, labels,
                                tag=f"PCA-MINE [{step}/{TOTAL_STEPS}]")
    log(f"    MI_MINE={mi_mine:.4f}")
    records.append(["PCA", frac, mi, mi_mine, acc1, acc5])

    # ── AutoEncoder ──────────────────────────────────────────
    step += 1
    log(f"\n[{step}/{TOTAL_STEPS}] ► AutoEncoder  (latent={k})")

    log("  Training:")
    Z_ae_rec = train_autoencoder(Z, k,
                                  tag=f"AE-Train [{step}/{TOTAL_STEPS}] ")

    with Spinner("Decoder  (LogReg lbfgs)"):
        mi, acc1, acc5 = evaluate_decoder(Z_ae_rec, labels)
    log(f"    MI={mi:.4f}  Top1={acc1:.4f}  Top5={acc5:.4f}")

    log("  MINE:")
    mi_mine = estimate_mi_mine(Z_ae_rec, labels,
                                tag=f"AE-MINE  [{step}/{TOTAL_STEPS}]")
    log(f"    MI_MINE={mi_mine:.4f}")
    records.append(["AutoEncoder", frac, mi, mi_mine, acc1, acc5])

    # ── Quantum ──────────────────────────────────────────────
    step += 1
    log(f"\n[{step}/{TOTAL_STEPS}] ► Quantum Amplitude Encoding  (k={k})")

    with Spinner("Quantum encode"):
        Z_q = quantum_encode_batch(Z[:, :k])

    with Spinner("Decoder  (LogReg lbfgs)"):
        mi, acc1, acc5 = evaluate_decoder(Z_q, labels)
    log(f"    MI={mi:.4f}  Top1={acc1:.4f}  Top5={acc5:.4f}")

    log("  MINE:")
    mi_mine = estimate_mi_mine(Z_q, labels,
                                tag=f"Q-MINE   [{step}/{TOTAL_STEPS}]")
    log(f"    MI_MINE={mi_mine:.4f}")
    records.append(["Quantum", frac, mi, mi_mine, acc1, acc5])

    # ── Budget summary ───────────────────────────────────────
    elapsed = time.time() - t_overall
    done    = b_idx + 1
    eta_tot = (elapsed / done * (len(BUDGETS) - done)) if done < len(BUDGETS) else 0
    log(f"\n  ✓ Budget {frac:.0%} complete │ elapsed {elapsed/60:.1f}m │ ETA ~{eta_tot/60:.1f}m")

# ============================================================
# SAVE RESULTS
# ============================================================

df = pd.DataFrame(records, columns=[
    "Method", "Budget", "MI_LowerBound",
    "MI_MINE", "Top1_Accuracy", "Top5_Accuracy"
])
csv_path = f"{OUT_DIR}/updated_results.csv"
df.to_csv(csv_path, index=False)

total_time = time.time() - t_overall
log("\n" + "="*60)
log("  FINAL RESULTS")
log("="*60)
log(df.to_string(index=False))
log(f"\n  CSV  → {csv_path}")
log(f"  Time → {int(total_time//60)}m {int(total_time%60)}s")

# ============================================================
# PLOTS
# ============================================================

log("\n  Generating plots...")
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["font.family"]  = "sans-serif"

METRIC_LABELS = {
    "MI_LowerBound": "MI Lower Bound (nats)",
    "Top1_Accuracy": "Top-1 Accuracy",
    "Top5_Accuracy": "Top-5 Accuracy",
    "MI_MINE":       "MI (MINE estimate)",
}
COLORS  = {"PCA": "#1f77b4", "AutoEncoder": "#ff7f0e", "Quantum": "#2ca02c"}
MARKERS = {"PCA": "o",       "AutoEncoder": "s",       "Quantum": "^"}

for metric, ylabel in METRIC_LABELS.items():
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in df.Method.unique():
        sub = df[df.Method == method].sort_values("Budget")
        ax.plot(sub.Budget, sub[metric],
                marker=MARKERS[method], color=COLORS[method],
                label=method, linewidth=2, markersize=7)
    ax.set_xlabel("Budget Fraction", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(ylabel, fontsize=13, fontweight="bold")
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([f"{b:.0%}" for b in BUDGETS])
    ax.legend(framealpha=0.9)
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    out_path = f"{OUT_DIR}/figures/{metric}.svg"
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    log(f"  Plot → {out_path}")

log("\n  ✓ ALL DONE — evaluation completed successfully.")