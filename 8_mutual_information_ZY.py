import numpy as np
import h5py
from sklearn.neighbors import NearestNeighbors
from scipy.special import digamma, gammaln
from tqdm import tqdm
import math

# -------------------------
# Configuration
# -------------------------
HDF5_FILE = "imagenet_representations.h5"
NUM_SAMPLES = 5000
K = 5
NUM_CLASSES = 100
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

# -------------------------
# KL entropy estimator (log-safe)
# -------------------------
def kl_entropy(X, k=5):
    n, d = X.shape

    nbrs = NearestNeighbors(n_neighbors=k + 1)
    nbrs.fit(X)
    distances, _ = nbrs.kneighbors(X)
    eps = distances[:, k]

    log_volume = (d / 2) * math.log(math.pi) - gammaln(d / 2 + 1)

    return (
        digamma(n) - digamma(k)
        + log_volume
        + (d / n) * np.sum(np.log(eps + 1e-12))
    )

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

# -------------------------
# Select top-N classes
# -------------------------
unique, counts = np.unique(labels, return_counts=True)
top_classes = unique[np.argsort(counts)[-NUM_CLASSES:]]

mask = np.isin(labels, top_classes)

labels = labels[mask]
layers = {k: v[mask] for k, v in layers.items()}

# -------------------------
# MI computation
# -------------------------
results = {}

for name, Z in layers.items():
    print(f"\nComputing I(Z;Y) for {name}")

    idx = np.random.choice(Z.shape[0], NUM_SAMPLES, replace=False)
    Z_sub = Z[idx]
    Y_sub = labels[idx]

    # normalize
    Z_sub = (Z_sub - Z_sub.mean(axis=0)) / (Z_sub.std(axis=0) + 1e-8)

    H_Z = kl_entropy(Z_sub, k=K)

    H_Z_given_Y = 0.0
    for y in np.unique(Y_sub):
        Z_y = Z_sub[Y_sub == y]
        if len(Z_y) > K:
            H_Z_given_Y += (len(Z_y) / len(Z_sub)) * kl_entropy(Z_y, k=K)

    MI = H_Z - H_Z_given_Y
    results[name] = MI

    print(f"I(Z;Y) for {name}: {MI:.3f}")

# -------------------------
# Summary
# -------------------------
print("\nMutual Information Summary:")
for k, v in results.items():
    print(f"{k}: {v:.3f}")
