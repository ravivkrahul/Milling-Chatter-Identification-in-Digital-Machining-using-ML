"""Comparison of the two models on Dataset 25: the table and figure of report Section 5.3.

Both models get the stability formula and 15 test cuts, and return a stable/chatter
map. They are scored on the 226 stored cuts of Dataset 25 against what each cut's
own signal shows, because the database labels ignore process damping.

Run:  python compare_models.py   (about 8 minutes)
Writes results/comparison_table.csv, tests_partition.csv, tests_knn.csv and
figures/comparison_maps.png.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_io import FIG, RES, load_boundary, load_params
from features import signal_labels
from model_knn import physics_knn
from model_partitioning import load_uniforms, sample_partition

STABLE_C, CHATTER_C = (0.12, 0.47, 0.71), (0.84, 0.15, 0.16)


def score(pred, truth, low):
    acc = lambda m: 100 * np.mean(pred[m] == truth[m])
    rc = 100 * np.sum(pred & truth) / truth.sum()
    rs = 100 * np.sum(~pred & ~truth) / (~truth).sum()
    return [acc(np.ones_like(truth)), acc(low), acc(~low), rc, rs, np.sqrt(rc * rs)]


def plot_maps(L, truth, S, K, bo, bl, path):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    bl_part = S["BLfinal"].mean(axis=0)
    for p, ax in enumerate(axs):
        if p == 1:                                                # KNN prediction as background shading
            OM, BB = np.meshgrid(K["grid_omega"], K["grid_b"])
            Z = K["knn"].predict(np.column_stack([OM.ravel(), BB.ravel() * 1e6])).reshape(OM.shape)
            ax.imshow(Z, origin="lower", aspect="auto", alpha=0.18, vmin=0, vmax=1,
                      cmap=matplotlib.colors.ListedColormap([STABLE_C, CHATTER_C]),
                      extent=[OM.min(), OM.max(), BB.min() * 1e3, BB.max() * 1e3])
        ax.scatter(L["omega"][~truth], L["b"][~truth] * 1e3, s=14, color=STABLE_C, label="stable (signal)")
        ax.scatter(L["omega"][truth], L["b"][truth] * 1e3, s=14, color=CHATTER_C, label="chatter (signal)")
        ax.plot(bo, bl * 1e3, "k-", lw=1.2, label="formula boundary")
        if p == 0:
            tt, u = S["tests"], S["tests"]["result"] == "U"
            ax.plot(S["omG"], bl_part * 1e3, "-", color=(0.95, 0.55, 0.1), lw=2, label="partitioning map")
            ax.set_title(f"Sample partitioning ({len(tt)} tests)")
        else:
            tt, u = K["tests"], K["tests"]["unstable"]
            ax.set_title(f"Physics-informed KNN ({len(tt)} tests); shading = KNN prediction")
        ax.plot(tt["omega"][u], tt["b_mm"][u], "kx", ms=8, mew=1.5, label="test (x chatter, o stable)")
        ax.plot(tt["omega"][~u], tt["b_mm"][~u], "ko", ms=6, mfc="none")
        ax.set(xlim=(800, 12200), ylim=(0, 26), xlabel="Spindle speed Ω (rpm)", ylabel="Axial depth b (mm)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(n=25, n_tests=15):
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    P = load_params()
    print(f"Labelling the stored cuts of Dataset {n} from their signals...")
    L = signal_labels(n, P)
    truth = L["signalChatter"].to_numpy()
    low = L["omega"].to_numpy() <= 2000

    print("Model 1: sample partitioning")
    S = sample_partition(P, n, n_tests, uniforms=load_uniforms())
    pred_part = L["b"].to_numpy() > np.interp(L["omega"], S["omG"], S["BLfinal"].mean(axis=0))
    print("Model 2: physics-informed KNN")
    K = physics_knn(P, n, n_tests)
    pred_knn = K["knn"].predict(np.column_stack([L["omega"], L["b"] * 1e6])).astype(bool)
    pred_form = L["chatter"].to_numpy()

    table = pd.DataFrame([score(p, truth, low) for p in (pred_form, pred_part, pred_knn)],
                         columns=["acc_all", "acc_le2000rpm", "acc_gt2000rpm", "chatter_recall", "stable_recall", "gmean"])
    table.insert(0, "tests", [0, len(S["tests"]), len(K["tests"])])
    table.insert(0, "model", ["Stability formula only", "Sample partitioning", "Physics-informed KNN"])
    table.to_csv(RES / "comparison_table.csv", index=False)
    S["tests"].to_csv(RES / "tests_partition.csv", index=False)
    K["tests"].to_csv(RES / "tests_knn.csv", index=False)
    print(f"\nTruth: {truth.sum()} chatter, {(~truth).sum()} stable of {len(truth)} cuts")
    print(table.round(1).to_string(index=False))
    print("Partitioning parameter errors (%):", S["pct_error"].round(1).to_dict())

    bo, bl = load_boundary(n)
    plot_maps(L, truth, S, K, bo, bl, FIG / "comparison_maps.png")


if __name__ == "__main__":
    main()
