import numpy as np
import h5py
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
import math
from scipy.special import digamma, gammaln   # <-- THIS LINE MUST EXIST


# -------------------------
# Configuration
# -------------------------
HDF5_FILE = "imagenet_representations.h5"
NUM_SAMPLES = 5000
K = 5
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

# -------------------------
# Kozachenko–Leonenko entropy estimator
# -------------------------
def kl_entropy(X, k=5):
    """
    X: [N, D] numpy array
    Returns differential entropy estimate
    """
    n, d = X.shape

    nbrs = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nbrs.fit(X)

    distances, _ = nbrs.kneighbors(X)
    eps = distances[:, k]

    log_volume_unit_ball = (d / 2) * math.log(math.pi) - gammaln(d / 2 + 1)

    entropy = (
        digamma(n) - digamma(k)
        + log_volume_unit_ball
        + (d / n) * np.sum(np.log(eps + 1e-12))
    )

    return entropy

# -------------------------
# Load data
# -------------------------
with h5py.File(HDF5_FILE, "r") as f:
    layers = {
        "layer1": f["layer1"][:],
        "layer3": f["layer3"][:],
        "avgpool": f["avgpool"][:],
    }

# -------------------------
# Entropy computation
# -------------------------
results = {}

for name in tqdm(layers.keys(), desc="Estimating entropy per layer"):
    print(f"\nProcessing {name}...")

    Z = layers[name]

    # subsample
    idx = np.random.choice(Z.shape[0], NUM_SAMPLES, replace=False)
    Z_sub = Z[idx]

    # normalize (z-score)
    Z_sub = (Z_sub - Z_sub.mean(axis=0)) / (Z_sub.std(axis=0) + 1e-8)

    # estimate entropy
    H = kl_entropy(Z_sub, k=K)

    results[name] = H
    print(f"Estimated entropy for {name}: {H:.3f}")

# -------------------------
# Summary
# -------------------------
print("\nEntropy summary (relative values):")
for k, v in results.items():
    print(f"{k}: {v:.3f}")
