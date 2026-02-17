# ============================================================
# Quantum Encoding of Neural Representations (Qiskit)
# ============================================================
import os
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import h5py
from tqdm import tqdm
from math import ceil, log2

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss

# ============================================================
# Configuration
# ============================================================
HDF5_FILE = "imagenet_representations.h5"

NUM_SAMPLES = 1500          # smaller for quantum simulation
TOP_K_CLASSES = 50          # reduce further for speed
BUDGET_FRACTIONS = [0.05, 0.10, 0.25, 0.50]

RANDOM_SEED = 42
MAX_ITER = 2000
C_REG = 0.1

np.random.seed(RANDOM_SEED)

# ============================================================
# Load data
# ============================================================
with h5py.File(HDF5_FILE, "r") as f:
    layers = {
        "layer1": f["layer1"][:],
        "layer3": f["layer3"][:],
        "avgpool": f["avgpool"][:],
    }
    labels = f["labels"][:]

# ------------------------------------------------------------
# Subsample
# ------------------------------------------------------------
idx = np.random.choice(len(labels), NUM_SAMPLES, replace=False)
labels = labels[idx]
layers = {k: v[idx] for k, v in layers.items()}

# ------------------------------------------------------------
# Restrict to Top-K classes
# ------------------------------------------------------------
unique, counts = np.unique(labels, return_counts=True)
top_classes = unique[np.argsort(counts)[-TOP_K_CLASSES:]]

mask = np.isin(labels, top_classes)
labels = labels[mask]
layers = {k: v[mask] for k, v in layers.items()}

print(f"[INFO] Samples: {len(labels)}, Classes: {TOP_K_CLASSES}")

# ------------------------------------------------------------
# Label entropy
# ------------------------------------------------------------
values, counts = np.unique(labels, return_counts=True)
p = counts / counts.sum()
H_Y = -np.sum(p * np.log(p))
print(f"[INFO] Label entropy H(Y): {H_Y:.3f}")

# ============================================================
# MI lower bound
# ============================================================
def mi_lower_bound(Z, Y):
    Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-8)

    X_train, X_test, y_train, y_test = train_test_split(
        Z, Y, test_size=0.3, stratify=Y, random_state=RANDOM_SEED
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
# Quantum amplitude encoding
# ============================================================
def quantum_encode(z):
    """
    z: 1D numpy array
    Returns measurement probabilities
    """
    z = z / (np.linalg.norm(z) + 1e-12)

    dim = len(z)
    n_qubits = ceil(log2(dim))
    padded_dim = 2 ** n_qubits

    z_padded = np.zeros(padded_dim)
    z_padded[:dim] = z

    state = Statevector(z_padded)
    probs = np.abs(state.data) ** 2

    return probs[:dim]

# ============================================================
# Quantum compression experiments
# ============================================================
results = {}

for name, Z in layers.items():
    print("\n====================================")
    print(f"[INFO] Quantum encoding layer: {name}")
    print("====================================")

    d = Z.shape[1]
    results[name] = {}

    # normalize
    Z_norm = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-8)

    for frac in tqdm(BUDGET_FRACTIONS, desc=f"{name} quantum budgets"):
        k = max(2, int(frac * d))

        Z_trunc = Z_norm[:, :k]

        # Quantum encode each sample
        Z_quantum = []
        for z in tqdm(Z_trunc, leave=False):
            probs = quantum_encode(z)
            Z_quantum.append(probs)

        Z_quantum = np.array(Z_quantum)

        mi = mi_lower_bound(Z_quantum, labels)
        results[name][frac] = mi

        print(
            f"[RESULT] Budget {frac:.2f} | "
            f"dim {k:4d} | "
            f"qubits {ceil(log2(k))} | "
            f"MI {mi:.3f}"
        )

# ============================================================
# Summary
# ============================================================
print("\n====================================")
print(" QUANTUM COMMUNICATION RESULTS")
print("====================================")

for layer, vals in results.items():
    print(f"\n{layer}:")
    for frac, mi in vals.items():
        print(f"  {frac:.2f} → MI {mi:.3f}")
