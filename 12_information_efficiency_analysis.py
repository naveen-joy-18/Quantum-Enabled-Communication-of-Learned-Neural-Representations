import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# OUTPUT DIRECTORIES
# ============================================================
FIG_DIR = os.path.join("figures", "information_efficiency")
CSV_DIR = os.path.join("results", "information_efficiency")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

# ============================================================
# DATA (LOCKED FROM YOUR ACTUAL RUNS)
# ============================================================

budget_fractions = np.array([0.05, 0.10, 0.25, 0.50])

dims = {
    "layer1": 256,
    "layer3": 1024,
    "avgpool": 2048
}

# ---------------- Classical MI ----------------
classical_mi = {
    "layer1": np.array([0.248, 0.492, 0.901, 0.997]),
    "layer3": np.array([1.848, 2.247, 2.364, 2.884]),
    "avgpool": np.array([3.327, 3.788, 4.130, 4.176])
}

classical_bits = {
    k: budget_fractions * d for k, d in dims.items()
}

# ---------------- Quantum MI ----------------
quantum_mi = {
    "layer1": np.array([0.005, 0.168, 0.205, 0.308]),
    "layer3": np.array([0.269, 0.613, 0.856, 1.103]),
    "avgpool": np.array([1.870, 2.347, 2.521, 2.732])
}

quantum_qubits = {
    "layer1": np.array([4, 5, 6, 7]),
    "layer3": np.array([6, 7, 8, 9]),
    "avgpool": np.array([7, 8, 9, 10])
}

# ============================================================
# COMPUTE INFORMATION EFFICIENCY
# ============================================================
records = []

for layer in dims:
    for i, frac in enumerate(budget_fractions):
        rec = {
            "layer": layer,
            "budget_fraction": frac,
            "classical_bits": classical_bits[layer][i],
            "classical_mi": classical_mi[layer][i],
            "classical_mi_per_bit": classical_mi[layer][i] / classical_bits[layer][i],
            "quantum_qubits": quantum_qubits[layer][i],
            "quantum_mi": quantum_mi[layer][i],
            "quantum_mi_per_qubit": quantum_mi[layer][i] / quantum_qubits[layer][i],
        }
        records.append(rec)

df_all = pd.DataFrame(records)

# ============================================================
# SAVE CSV FILES
# ============================================================

# Combined CSV (main result table)
combined_csv = os.path.join(CSV_DIR, "information_efficiency_all_layers.csv")
df_all.to_csv(combined_csv, index=False)
print(f"[SAVED] {combined_csv}")

# Per-layer CSVs (appendix / analysis)
for layer in dims:
    df_layer = df_all[df_all["layer"] == layer]
    layer_csv = os.path.join(
        CSV_DIR,
        f"information_efficiency_{layer}.csv"
    )
    df_layer.to_csv(layer_csv, index=False)
    print(f"[SAVED] {layer_csv}")

# ============================================================
# PLOT 1: Combined efficiency plot
# ============================================================

plt.figure(figsize=(10, 6))

for layer in dims:
    df_layer = df_all[df_all["layer"] == layer]

    plt.plot(
        df_layer["classical_bits"],
        df_layer["classical_mi_per_bit"],
        marker="o",
        linestyle="--",
        linewidth=2,
        label=f"{layer} (classical)"
    )

    plt.plot(
        df_layer["quantum_qubits"],
        df_layer["quantum_mi_per_qubit"],
        marker="s",
        linestyle="-",
        linewidth=2,
        label=f"{layer} (quantum)"
    )

plt.xlabel("Communication budget (bits / qubits)")
plt.ylabel("Information efficiency (MI per unit)")
plt.title("Information Efficiency: Classical vs Quantum Communication")
plt.legend()
plt.grid(True)
plt.tight_layout()

out_path = os.path.join(
    FIG_DIR,
    "information_efficiency_classical_vs_quantum.png"
)
plt.savefig(out_path, dpi=300)
plt.close()
print(f"[SAVED] {out_path}")

# ============================================================
# PLOT 2: Per-layer efficiency plots
# ============================================================

for layer in dims:
    df_layer = df_all[df_all["layer"] == layer]

    plt.figure(figsize=(7, 5))

    plt.plot(
        df_layer["classical_bits"],
        df_layer["classical_mi_per_bit"],
        marker="o",
        linestyle="--",
        linewidth=2,
        label="Classical"
    )

    plt.plot(
        df_layer["quantum_qubits"],
        df_layer["quantum_mi_per_qubit"],
        marker="s",
        linestyle="-",
        linewidth=2,
        label="Quantum"
    )

    plt.xlabel("Communication budget (bits / qubits)")
    plt.ylabel("MI per unit")
    plt.title(f"Information Efficiency — {layer}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    fname = f"information_efficiency_{layer}.png"
    out_path = os.path.join(FIG_DIR, fname)
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"[SAVED] {out_path}")
