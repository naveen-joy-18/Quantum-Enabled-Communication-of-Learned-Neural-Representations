import os
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# PATHS
# ============================================================
CSV_PATH = "results/information_efficiency/information_efficiency_all_layers.csv"
OUT_DIR = "quantum_transfer_results/figures"

EFF_DIR = os.path.join(OUT_DIR, "efficiency")
RAW_DIR = os.path.join(OUT_DIR, "raw_mi")

os.makedirs(EFF_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================
df = pd.read_csv(CSV_PATH)

# ============================================================
# STYLE (SVG SAFE)
# ============================================================
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "svg.fonttype": "none"   # keep text editable
})

layers = df["layer"].unique()

# ============================================================
# 1. INFORMATION EFFICIENCY — COMBINED
# ============================================================
plt.figure(figsize=(9, 6))

for layer in layers:
    sub = df[df["layer"] == layer]

    # Classical
    plt.plot(
        sub["classical_bits"],
        sub["classical_mi_per_bit"],
        marker="o",
        linestyle="--",
        label=f"{layer} (classical)"
    )

    # Quantum
    plt.plot(
        sub["quantum_qubits"],
        sub["quantum_mi_per_qubit"],
        marker="s",
        linestyle="-",
        label=f"{layer} (quantum)"
    )

plt.xlabel("Communication budget (bits / qubits)")
plt.ylabel("Information efficiency (MI per unit)")
plt.title("Information Efficiency: Classical vs Quantum")
plt.legend()
plt.grid(True)
plt.tight_layout()

out = os.path.join(EFF_DIR, "information_efficiency_classical_vs_quantum.svg")
plt.savefig(out, format="svg")
plt.close()
print(f"[SAVED] {out}")

# ============================================================
# 2. PER-LAYER EFFICIENCY PLOTS
# ============================================================
for layer in layers:
    sub = df[df["layer"] == layer]

    plt.figure(figsize=(7, 5))

    plt.plot(
        sub["classical_bits"],
        sub["classical_mi_per_bit"],
        marker="o",
        linestyle="--",
        label="Classical"
    )

    plt.plot(
        sub["quantum_qubits"],
        sub["quantum_mi_per_qubit"],
        marker="s",
        linestyle="-",
        label="Quantum"
    )

    plt.xlabel("Communication budget (bits / qubits)")
    plt.ylabel("MI per unit")
    plt.title(f"Information Efficiency — {layer}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out = os.path.join(EFF_DIR, f"information_efficiency_{layer}.svg")
    plt.savefig(out, format="svg")
    plt.close()

    print(f"[SAVED] {out}")

# ============================================================
# 3. RAW MI vs BUDGET (APPENDIX)
# ============================================================
for layer in layers:
    sub = df[df["layer"] == layer]

    plt.figure(figsize=(7, 5))

    plt.plot(
        sub["budget_fraction"],
        sub["classical_mi"],
        marker="o",
        linestyle="--",
        label="Classical"
    )

    plt.plot(
        sub["budget_fraction"],
        sub["quantum_mi"],
        marker="s",
        linestyle="-",
        label="Quantum"
    )

    plt.xlabel("Budget fraction")
    plt.ylabel("Mutual Information I(Z;Y)")
    plt.title(f"Raw MI vs Budget — {layer}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out = os.path.join(RAW_DIR, f"mi_vs_budget_{layer}.svg")
    plt.savefig(out, format="svg")
    plt.close()

    print(f"[SAVED] {out}")

print("\nALL plots successfully regenerated in SVG format.")
