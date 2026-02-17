import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import h5py
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss

# ============================
# CONFIG
# ============================
SEED = 42
np.random.seed(SEED)

HDF5_FILE = "imagenet_representations.h5"
OUT_DIR = "quantum_transfer_results/ablation"

os.makedirs(f"{OUT_DIR}/data", exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)
os.makedirs(f"{OUT_DIR}/logs", exist_ok=True)

LAYERS = {
    "layer1": 256,
    "layer3": 1024,
    "avgpool": 2048
}

SUBSAMPLE_PER_CLASS = 5    # <<<<<< KEY FIX
ABLATION_FRAC = 0.25
NOISE_STD = 0.5
MAX_ITER = 1000            # reduced, still safe
C_REG = 0.1

# ============================
# LOAD + STRATIFIED SUBSAMPLE
# ============================
print("[INFO] Loading representations...")
with h5py.File(HDF5_FILE, "r") as f:
    labels_all = f["labels"][:]
    reps_all = {k: f[k][:] for k in LAYERS}

print("[INFO] Stratified subsampling for ablation...")
idx = []
for c in np.unique(labels_all):
    c_idx = np.where(labels_all == c)[0]
    if len(c_idx) > SUBSAMPLE_PER_CLASS:
        idx.extend(np.random.choice(c_idx, SUBSAMPLE_PER_CLASS, replace=False))
    else:
        idx.extend(c_idx)

idx = np.array(idx)
labels = labels_all[idx]
reps = {k: v[idx] for k, v in reps_all.items()}

print(f"[INFO] Subsample size: {len(labels)} samples")

# ============================
# LABEL ENTROPY
# ============================
vals, cnts = np.unique(labels, return_counts=True)
p = cnts / cnts.sum()
H_Y = -np.sum(p * np.log(p))
print(f"[INFO] Label entropy H(Y): {H_Y:.3f}")

# ============================
# MI FUNCTION
# ============================
def mi_lower_bound(Z, Y):
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)

    Xtr, Xte, ytr, yte = train_test_split(
        Z, Y, test_size=0.3, stratify=Y, random_state=SEED
    )

    clf = LogisticRegression(
        max_iter=MAX_ITER,
        solver="saga",
        multi_class="multinomial",
        n_jobs=-1,
        C=C_REG
    )

    clf.fit(Xtr, ytr)
    probs = clf.predict_proba(Xte)
    ce = log_loss(yte, probs, labels=clf.classes_)
    return H_Y - ce

# ============================
# ABLATION
# ============================
records = []

print("\n[INFO] Starting FAST ablation analysis...\n")

for layer, dim in tqdm(LAYERS.items(), desc="Layers"):
    print(f"\n[LAYER] {layer}")

    Z = reps[layer]
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)

    print("[BASELINE] Computing baseline MI...")
    t0 = time.time()
    base_mi = mi_lower_bound(Z, labels)
    print(f"[BASELINE] MI={base_mi:.4f} | {time.time()-t0:.1f}s")

    var = Z.var(axis=0)
    k = int(ABLATION_FRAC * dim)

    top_idx = np.argsort(var)[-k:]
    bottom_idx = np.argsort(var)[:k]

    ablations = {
        "baseline": Z,
        "top_variance_only": Z[:, top_idx],
        "bottom_variance_only": Z[:, bottom_idx],
        "random_mask": Z * (np.random.rand(*Z.shape) > 0.5),
        "noise_added": Z + NOISE_STD * np.random.randn(*Z.shape),
        "shuffled": np.random.permutation(Z)
    }

    for name, Z_mod in tqdm(ablations.items(), desc=f"{layer} ablations", leave=False):
        t0 = time.time()
        mi = mi_lower_bound(Z_mod, labels)
        records.append([layer, name, mi, mi / base_mi])
        print(f"  {name}: MI={mi:.4f} | rel={mi/base_mi:.3f} | {time.time()-t0:.1f}s")

# ============================
# SAVE RESULTS
# ============================
df = pd.DataFrame(records, columns=["layer", "ablation", "MI", "relative_MI"])
df.to_csv(f"{OUT_DIR}/data/ablation_results.csv", index=False)

plt.rcParams["svg.fonttype"] = "none"

for layer in LAYERS:
    sub = df[df.layer == layer]
    plt.figure(figsize=(8, 5))
    plt.bar(sub.ablation, sub.relative_MI)
    plt.ylabel("Relative MI")
    plt.title(f"Ablation Analysis — {layer}")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/figures/ablation_{layer}.svg", format="svg")
    plt.close()

print("\n[DONE] FAST ablation analysis completed.")
