# ============================================================
# THREAD SAFETY (WINDOWS — MUST BE FIRST)
# ============================================================
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# ============================================================
# Imports
# ============================================================
import numpy as np
import h5py
from sklearn.decomposition import IncrementalPCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss
from tqdm import tqdm

# ============================================================
# Configuration (LOCKED)
# ============================================================
HDF5_FILE = "imagenet_representations.h5"

NUM_SAMPLES = 15000            # before class filtering
TOP_K_CLASSES = 100            # CRITICAL
BUDGET_FRACTIONS = [0.05, 0.10, 0.25, 0.50]
BITS_PER_COEFF = 8

RANDOM_SEED = 42
MAX_ITER = 2000
C_REG = 0.1
BASE_BATCH_SIZE = 512          # base batch size

np.random.seed(RANDOM_SEED)

# ============================================================
# Load representations
# ============================================================
with h5py.File(HDF5_FILE, "r") as f:
    layers = {
        "layer1": f["layer1"][:],
        "layer3": f["layer3"][:],
        "avgpool": f["avgpool"][:],
    }
    labels = f["labels"][:]

# ------------------------------------------------------------
# Global subsample
# ------------------------------------------------------------
idx = np.random.choice(len(labels), NUM_SAMPLES, replace=False)
labels = labels[idx]
layers = {k: v[idx] for k, v in layers.items()}

# ------------------------------------------------------------
# Restrict to Top-K most frequent classes
# ------------------------------------------------------------
unique, counts = np.unique(labels, return_counts=True)
top_classes = unique[np.argsort(counts)[-TOP_K_CLASSES:]]

mask = np.isin(labels, top_classes)
labels = labels[mask]
layers = {k: v[mask] for k, v in layers.items()}

print(f"[INFO] Using Top-{TOP_K_CLASSES} classes")
print(f"[INFO] Samples after filtering: {len(labels)}")

# ------------------------------------------------------------
# Label entropy H(Y)
# ------------------------------------------------------------
values, counts = np.unique(labels, return_counts=True)
p = counts / counts.sum()
H_Y = -np.sum(p * np.log(p))
print(f"[INFO] Label entropy H(Y): {H_Y:.3f}")

# ============================================================
# MI LOWER BOUND (LINEAR PROBE)
# ============================================================
def mi_lower_bound(Z, Y):
    Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-8)

    X_train, X_test, y_train, y_test = train_test_split(
        Z, Y,
        test_size=0.3,
        stratify=Y,
        random_state=RANDOM_SEED
    )

    clf = LogisticRegression(
        solver="saga",
        multi_class="multinomial",
        C=C_REG,
        max_iter=MAX_ITER
    )

    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)
    ce = log_loss(y_test, probs, labels=clf.classes_)

    return H_Y - ce

# ============================================================
# CLASSICAL COMPRESSION (INCREMENTAL PCA)
# ============================================================
results = {}

for name, Z in layers.items():
    print("\n====================================")
    print(f"[INFO] Layer: {name}")
    print(f"[INFO] Original dimension: {Z.shape[1]}")
    print("====================================")

    d = Z.shape[1]
    results[name] = {}

    # Normalize once
    Z_norm = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-8)

    max_bits = max(BUDGET_FRACTIONS) * d
    max_components = max(1, int(max_bits // BITS_PER_COEFF))

    # --------------------------------------------------------
    # CRITICAL FIX: batch size >= n_components
    # --------------------------------------------------------
    effective_batch_size = max(BASE_BATCH_SIZE, max_components)

    print(
        f"[INFO] Fitting IncrementalPCA with "
        f"{max_components} components | "
        f"batch size = {effective_batch_size}"
    )

    ipca = IncrementalPCA(
        n_components=max_components,
        batch_size=effective_batch_size
    )

    # --------------------------------------------------------
    # Incremental PCA fit (safe)
    # --------------------------------------------------------
    for i in tqdm(
        range(0, Z_norm.shape[0], effective_batch_size),
        desc=f"{name} PCA batches"
    ):
        batch = Z_norm[i:i + effective_batch_size]
        if batch.shape[0] >= max_components:
            ipca.partial_fit(batch)

    print("[INFO] Incremental PCA fit completed")

    Z_pca_full = ipca.transform(Z_norm)

    # --------------------------------------------------------
    # Budgets
    # --------------------------------------------------------
    for frac in tqdm(BUDGET_FRACTIONS, desc=f"{name} budgets"):
        bits = int(frac * d)
        n_comp = max(1, bits // BITS_PER_COEFF)

        Z_pca = Z_pca_full[:, :n_comp]

        # Uniform quantization
        z_min = Z_pca.min(axis=0)
        z_max = Z_pca.max(axis=0)
        scale = (z_max - z_min) + 1e-8

        Z_q = np.round((Z_pca - z_min) / scale * 255)
        Z_q = np.clip(Z_q, 0, 255)
        Z_deq = Z_q / 255 * scale + z_min

        # Reconstruction
        Z_rec = Z_deq @ ipca.components_[:n_comp] + ipca.mean_

        mi = mi_lower_bound(Z_rec, labels)
        results[name][frac] = mi

        print(
            f"[RESULT] Budget {frac:.2f} | "
            f"components {n_comp:4d} | "
            f"MI {mi:.3f}"
        )

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n====================================")
print(" CLASSICAL COMPRESSION RESULTS (FINAL)")
print("====================================")

for layer, vals in results.items():
    print(f"\n{layer}:")
    for frac, mi in vals.items():
        print(f"  {frac:.2f} → MI {mi:.3f}")
