# ============================================================
# SHAP ANALYSIS — AVGPOOL (FINAL, COLORED, REVIEWER-SAFE)
# ============================================================

import os
import numpy as np
import h5py
import shap
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from scipy.stats import gaussian_kde

# ============================================================
# CONFIG
# ============================================================
SEED = 42
np.random.seed(SEED)

OUT_DIR = "quantum_transfer_results/shap_appendix_v4"
os.makedirs(f"{OUT_DIR}/data", exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)
os.makedirs(f"{OUT_DIR}/logs", exist_ok=True)

MAX_CLASSES = 100
MAX_SAMPLES = 1000
MAX_ITER = 1000
TOP_K = 20

# ------------------------------------------------------------
# Matplotlib style (journal-grade)
# ------------------------------------------------------------
plt.rcParams.update({
    "svg.fonttype": "none",
    "figure.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ============================================================
# LOAD DATA
# ============================================================
with h5py.File("imagenet_representations.h5", "r") as f:
    Z = f["avgpool"][:]
    labels = f["labels"][:]

# Top-100 classes (deterministic)
classes = np.unique(labels)[:MAX_CLASSES]
mask = np.isin(labels, classes)
Z = Z[mask]
labels = labels[mask]

# Subsample
idx = np.random.choice(len(labels), min(MAX_SAMPLES, len(labels)), replace=False)
Z = Z[idx]
labels = labels[idx]

# Normalize
Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-8)

print(f"[INFO] SHAP samples: {len(labels)}, classes: {len(np.unique(labels))}")

# ============================================================
# TRAIN LINEAR DECODER (STABLE SOLVER)
# ============================================================
Xtr, Xte, ytr, yte = train_test_split(
    Z, labels, test_size=0.3, stratify=labels, random_state=SEED
)

clf = LogisticRegression(
    max_iter=MAX_ITER,
    solver="lbfgs",
    multi_class="multinomial",
    n_jobs=1
)
clf.fit(Xtr, ytr)

# ============================================================
# LINEAR SHAP (NEW API, NO WARNINGS)
# ============================================================
print("[INFO] Computing Linear SHAP values...")

masker = shap.maskers.Independent(Xtr)
explainer = shap.LinearExplainer(clf, masker)

X_shap = Xte[:200]
shap_values = explainer(X_shap).values
# shape: [samples, features, classes]
shap_values = np.moveaxis(shap_values, -1, 0)
# -> [classes, samples, features]

# ============================================================
# GLOBAL AGGREGATION (REVIEWER-SAFE)
# ============================================================
mean_abs_shap = np.mean(np.abs(shap_values), axis=(0, 1))
mean_signed_shap = np.mean(shap_values, axis=(0, 1))

np.save(f"{OUT_DIR}/data/mean_abs_shap.npy", mean_abs_shap)
np.save(f"{OUT_DIR}/data/mean_signed_shap.npy", mean_signed_shap)

# ============================================================
# FIGURE 8a — GLOBAL SIGNED SHAP IMPORTANCE
# ============================================================
top_idx = np.argsort(mean_abs_shap)[-TOP_K:]
vals_mag = mean_abs_shap[top_idx]
vals_signed = mean_signed_shap[top_idx]

norm = mpl.colors.TwoSlopeNorm(
    vmin=vals_signed.min(),
    vcenter=0.0,
    vmax=vals_signed.max()
)
cmap = plt.cm.coolwarm
colors = cmap(norm(vals_signed))

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.barh(range(TOP_K), vals_mag, color=colors, edgecolor="black", linewidth=0.3)
ax.set_yticks(range(TOP_K))
ax.set_yticklabels([f"Feature {i}" for i in top_idx])
ax.set_xlabel("Mean |SHAP value|")
ax.set_title("Global SHAP Importance with Signed Contribution (AvgPool)")
ax.grid(axis="x", alpha=0.25)

sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, pad=0.02)
cbar.set_label("Mean signed SHAP value")

fig.tight_layout()
fig.savefig(f"{OUT_DIR}/figures/Figure8a_shap_global_signed_importance_avgpool.svg")
plt.close(fig)

# ============================================================
# FIGURE 8b — SIGNED SHAP DENSITY
# ============================================================
density = gaussian_kde(mean_signed_shap)
xs = np.linspace(mean_signed_shap.min(), mean_signed_shap.max(), 500)

fig, ax = plt.subplots(figsize=(6.8, 4.2))
ax.plot(xs, density(xs), color="#2C7BB6", linewidth=2)
ax.fill_between(xs, density(xs), color="#ABD9E9", alpha=0.85)
ax.axvline(0, color="black", linestyle="--", linewidth=1)
ax.set_xlabel("Mean signed SHAP value")
ax.set_ylabel("Density")
ax.set_title("Distribution of Signed SHAP Contributions (AvgPool)")
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(f"{OUT_DIR}/figures/Figure8b_shap_signed_density_avgpool.svg")
plt.close(fig)

# ============================================================
# FIGURE 8c — SHAP POLARITY BALANCE
# ============================================================
pos_frac = np.mean(mean_signed_shap > 0)
neg_frac = np.mean(mean_signed_shap < 0)

fig, ax = plt.subplots(figsize=(4.8, 4.8))
ax.pie(
    [pos_frac, neg_frac],
    labels=["Positive contribution", "Negative contribution"],
    colors=["#D7191C", "#2C7BB6"],
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops=dict(edgecolor="white", linewidth=1)
)
ax.set_title("Polarity of Feature Contributions (AvgPool)")

fig.tight_layout()
fig.savefig(f"{OUT_DIR}/figures/Figure8c_shap_polarity_balance_avgpool.svg")
plt.close(fig)

# ============================================================
# FIGURE 8d — VIOLIN PLOT (SIGNED SHAP)
# ============================================================
fig, ax = plt.subplots(figsize=(6.5, 4.2))

parts = ax.violinplot(
    mean_signed_shap,
    vert=False,
    showmeans=True,
    showmedians=True,
    showextrema=False
)

for pc in parts["bodies"]:
    pc.set_facecolor("#91BFDB")
    pc.set_edgecolor("black")
    pc.set_alpha(0.85)

parts["cmeans"].set_color("#D7191C")
parts["cmeans"].set_linewidth(2)
parts["cmedians"].set_color("black")
parts["cmedians"].set_linewidth(1.5)

ax.axvline(0, color="black", linestyle="--", linewidth=1)
ax.set_yticks([])
ax.set_xlabel("Mean signed SHAP value")
ax.set_title("Violin Plot of Signed SHAP Contributions (AvgPool)")
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()
fig.savefig(f"{OUT_DIR}/figures/Figure8d_shap_violin_signed_avgpool.svg")
plt.close(fig)

# ============================================================
# LOG
# ============================================================
with open(f"{OUT_DIR}/logs/shap_log.txt", "w") as f:
    f.write(
        "SHAP computed using exact LinearExplainer\n"
        "AvgPool representations, Top-100 ImageNet classes\n"
        "Global aggregation over samples and classes\n"
        "Figures: signed importance, density, polarity, violin\n"
    )

print("[DONE] SHAP appendix generated successfully.")
