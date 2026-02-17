import numpy as np
import h5py
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss
from tqdm import tqdm
import math

# -------------------------
# Configuration
# -------------------------
HDF5_FILE = "imagenet_representations.h5"
NUM_SAMPLES = 20000
RANDOM_SEED = 42
MAX_ITER = 1000

np.random.seed(RANDOM_SEED)

# -------------------------
# Load data
# -------------------------
with h5py.File(HDF5_FILE, "r") as f:
    layers = {
        "layer1": f["layer1"][:],
        "layer3": f["layer3"][:],
        "avgpool": f["avgpool"][:],
    }
    labels = f["labels"][:]

# subsample globally
idx = np.random.choice(len(labels), NUM_SAMPLES, replace=False)
labels = labels[idx]
layers = {k: v[idx] for k, v in layers.items()}

# label entropy H(Y)
values, counts = np.unique(labels, return_counts=True)
p = counts / counts.sum()
H_Y = -np.sum(p * np.log(p))

print(f"Label entropy H(Y): {H_Y:.3f}")

# -------------------------
# MI lower bound via decoder
# -------------------------
results = {}

for name, Z in layers.items():
    print(f"\nEstimating MI lower bound for {name}")

    # normalize
    Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-8)

    X_train, X_test, y_train, y_test = train_test_split(
        Z, labels, test_size=0.3, random_state=RANDOM_SEED, stratify=labels
    )

    clf = LogisticRegression(
        max_iter=MAX_ITER,
        multi_class="multinomial",
        solver="lbfgs",
        n_jobs=-1
    )

    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)
    ce = log_loss(y_test, probs, labels=clf.classes_)

    MI_lower = H_Y - ce
    results[name] = MI_lower

    print(f"MI lower bound for {name}: {MI_lower:.3f}")

# -------------------------
# Summary
# -------------------------
print("\nMutual Information Lower Bound Summary:")
for k, v in results.items():
    print(f"{k}: {v:.3f}")
