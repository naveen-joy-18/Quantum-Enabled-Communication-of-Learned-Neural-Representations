import os
import numpy as np
import pandas as pd
import pennylane as qml
import matplotlib.pyplot as plt
from tqdm import tqdm

# ============================
# CONFIG
# ============================
SEED = 42
np.random.seed(SEED)

OUT_DIR = "quantum_transfer_results/quantum_noise"
os.makedirs(f"{OUT_DIR}/data", exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)

BUDGETS = [0.05, 0.10, 0.25, 0.50]
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20]
BASE_DIM = 256   # example compressed dimension
SHOTS = None     # analytic

# ============================
# QUANTUM CIRCUIT
# ============================
def build_qnode(n_qubits, noise_type=None, noise_p=0.0):

    dev = qml.device(
        "default.mixed",
        wires=n_qubits,
        shots=SHOTS
    )

    @qml.qnode(dev)
    def circuit(x):
        # amplitude encoding
        qml.templates.AmplitudeEmbedding(
            x, wires=range(n_qubits), normalize=True
        )

        # noise injection
        if noise_type == "phase":
            for w in range(n_qubits):
                qml.PhaseDamping(noise_p, wires=w)

        if noise_type == "depolarizing":
            for w in range(n_qubits):
                qml.DepolarizingChannel(noise_p, wires=w)

        return qml.probs(wires=range(n_qubits))

    return circuit

# ============================
# METRIC (Entropy Proxy)
# ============================
def classical_entropy(p):
    p = np.clip(p, 1e-12, 1.0)
    return -np.sum(p * np.log(p))

# ============================
# EXPERIMENTS
# ============================
records = []

for frac in tqdm(BUDGETS, desc="Qubit removal"):
    dim = int(BASE_DIM * frac)
    n_qubits = int(np.ceil(np.log2(dim)))

    x = np.random.randn(2 ** n_qubits)
    x /= np.linalg.norm(x)

    circuit = build_qnode(n_qubits)
    probs = circuit(x)

    H = classical_entropy(probs)

    records.append([
        "qubit_removal", frac, 0.0, n_qubits, H
    ])

# ============================
# NOISE ABLATION
# ============================
for noise in ["phase", "depolarizing"]:
    for p in tqdm(NOISE_LEVELS, desc=f"{noise} noise"):
        n_qubits = 8
        x = np.random.randn(2 ** n_qubits)
        x /= np.linalg.norm(x)

        circuit = build_qnode(
            n_qubits,
            noise_type=noise,
            noise_p=p
        )

        probs = circuit(x)
        H = classical_entropy(probs)

        records.append([
            noise, 1.0, p, n_qubits, H
        ])

# ============================
# SAVE RESULTS
# ============================
df = pd.DataFrame(
    records,
    columns=[
        "ablation",
        "budget_frac",
        "noise_p",
        "n_qubits",
        "entropy"
    ]
)

df.to_csv(
    f"{OUT_DIR}/data/quantum_noise_ablation.csv",
    index=False
)

# ============================
# PLOTS (SVG)
# ============================
plt.rcParams["svg.fonttype"] = "none"

for ab in df.ablation.unique():
    sub = df[df.ablation == ab]

    plt.figure(figsize=(7, 4))
    plt.plot(
        sub.noise_p,
        sub.entropy,
        marker="o"
    )
    plt.xlabel("Noise probability")
    plt.ylabel("Output entropy")
    plt.title(f"Quantum robustness — {ab}")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"{OUT_DIR}/figures/{ab}_robustness.svg",
        format="svg"
    )
    plt.close()

print("[DONE] Quantum noise ablation completed successfully.")
