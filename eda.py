"""Exploratory data analysis: the six EDA figures of the report (Section 4).

Needs the complete database in data/mat/ (one folder per dataset, "Dataset 1" ...
"Dataset 155", as downloaded from Kaggle); it is not included because it is very
large. The first run builds data/grid_index.csv from all cut files (several minutes).

Run:  python eda.py
Writes to figures/:
  parameter_histograms.png   inputs across the 155 datasets
  class_balance.png          chatter fraction per dataset, distance from the boundary
  lobes_with_grid.png        stability boundary and simulated cuts for six datasets
  stable_vs_chatter.png      a stable and a chatter cut of Dataset 1 side by side
  indicators.png             chatter indicators for all cuts of Dataset 1
  noise_twins.png            the same cut with 0, 1 and 5 % noise
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_io import FIG, MAT, changed_vs_dataset1, load_boundary, load_cut, load_index, load_params
from features import cut_spectrum, poincare

BLUE, ORANGE, GREY = (0, 0.45, 0.74), (0.85, 0.33, 0.10), (0.6, 0.6, 0.6)


def pick_pair(Gd: pd.DataFrame):
    """At one speed: the stable cut just below the boundary and the chatter cut with
    b closest to 1.5 x b_lim (choosing the speed where that cut is closest to 1.5x)."""
    Gd = Gd[Gd["labelled"]]
    best, cs, cc = np.inf, None, None
    for om in sorted(Gd["omega"].unique()):
        Go = Gd[Gd["omega"] == om]
        if not Go["chatter"].any() or Go["chatter"].all():
            continue
        d = np.abs(Go["margin"] - 1.5) + 10 * (~Go["chatter"])
        if d.min() < best:
            best = d.min()
            st = Go[~Go["chatter"]]
            cs, cc = st.loc[st["b"].idxmax()], Go.loc[d.idxmin()]
    return cs, cc


def fig_parameters(P):
    nchg, imm = changed_vs_dataset1(P), P["a"] / P["d"]
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.5), constrained_layout=True)
    panels = [(P["fntx"], "$f_n$ tool x (Hz)", "Natural frequency", 20),
              (np.log10(P["ktx"]), "log$_{10}$ k tool x (N/m)", "Stiffness", 20),
              (P["zetatx"] * 100, "ζ tool x (%)", "Damping ratio", 20),
              (np.log10(P["ktc"]), "log$_{10}$ $k_{tc}$ (N/m²)", "Tangential cutting coeff.", 20),
              (imm[imm <= 1], "a / d", "Radial immersion (valid a only)", 10),
              (nchg, "# parameters changed vs DS1", "Distance from baseline", np.arange(27))]
    for a, (v, xl, ti, bins) in zip(ax.ravel(), panels):
        a.hist(v, bins=bins, color=BLUE, edgecolor="k", lw=0.4)
        a.set(xlabel=xl, title=ti)
    fig.suptitle("Parameter distributions across 155 datasets")
    fig.savefig(FIG / "parameter_histograms.png", dpi=150)
    plt.close(fig)


def fig_class_balance(G):
    GL = G[G["labelled"]]
    per = GL.groupby("Dataset")["chatter"].mean() * 100
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    ax[0].bar(per.index, per.values, color=BLUE, width=0.8)
    ax[0].set(xlabel="Dataset", ylabel="% chatter", title="Chatter fraction per dataset")
    ax[1].hist(np.log10(GL["margin"]), bins=80, color=BLUE, edgecolor="k", lw=0.3)
    ax[1].axvline(0, color="r")
    ax[1].text(0.02, ax[1].get_ylim()[1] * 0.9, "boundary", color="r", rotation=90)
    ax[1].set(xlabel="log$_{10}$(b / $b_{lim}$)", ylabel="cuts", title="Distance from the boundary")
    fig.suptitle("Class balance")
    fig.savefig(FIG / "class_balance.png", dpi=150)
    plt.close(fig)
    near = GL["margin"].between(0.8, 1.25, inclusive="neither").mean()
    print(f"  {len(GL)} labelled cuts, {100*GL['chatter'].mean():.1f} % chatter, "
          f"{100*near:.1f} % within -20/+25 % of the boundary")


def fig_lobes(G, datasets=(1, 3, 6, 43, 79, 126)):
    fig, ax = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for a, n in zip(ax.ravel(), datasets):
        bo, bl = load_boundary(n)
        Gd = G[G["Dataset"] == n]
        a.plot(bo, bl * 1e3, "k", lw=1.2, label="$b_{lim}$")
        for m, col, lab in [(~Gd["chatter"] & Gd["labelled"], BLUE, "stable"),
                            (Gd["chatter"], ORANGE, "chatter"), (~Gd["labelled"], GREY, "no label")]:
            a.scatter(Gd["omega"][m], Gd["b"][m] * 1e3, s=6, color=col, label=lab)
        a.set(ylim=(0, 1.1 * Gd["b"].max() * 1e3), xlim=(Gd["omega"].min(), Gd["omega"].max()), xlabel="Ω (rpm)",
              ylabel="b (mm)", title=f"DS {n}  ({100*Gd['chatter'][Gd['labelled']].mean():.0f} % chatter)")
    ax[0, 2].legend(loc="upper right", fontsize=8)
    fig.suptitle("Stability lobe diagrams and simulated grid points")
    fig.savefig(FIG / "lobes_with_grid.png", dpi=150)
    plt.close(fig)


def fig_stable_vs_chatter(P, Gd, n=1):
    nt, fn = int(P.loc[n, "nTeeth"]), P.loc[n, "fntx"]
    cs, cc = pick_pair(Gd)
    cuts = [load_cut(n, int(cs["y"])), load_cut(n, int(cc["y"]))]
    labs, cols = ["stable", "chatter"], [BLUE, ORANGE]
    fig = plt.figure(figsize=(12.5, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)
    for kk, c in enumerate(cuts):
        ftooth = nt * c["omega"] / 60
        win = c["t"] > c["t"][-1] - 0.1
        a = fig.add_subplot(gs[kk, 0]); a2 = a.twinx()
        a.plot(c["t"][win], c["xtpos"][win] * 1e6, color=BLUE, lw=0.8)
        a2.plot(c["t"][win], c["Forcex"][win], color=ORANGE, lw=0.8)
        a.set_ylabel("$x_t$ (µm)", color=BLUE); a2.set_ylabel("$F_x$ (N)", color=ORANGE)
        a.set(xlabel="t (s)", title=f"{labs[kk]}: tool displacement and force")
        sp = cut_spectrum(c["xtpos"], c["fs"], ftooth)
        a = fig.add_subplot(gs[kk, 1])
        a.plot(sp["f"], sp["A"] * 1e6, color=cols[kk], lw=0.8)
        for hm in np.arange(1, int(2000 / ftooth) + 1) * ftooth:
            a.axvline(hm, ls=":", color=GREY, lw=0.6)
        a.axvline(fn, ls="--", color="k", lw=0.8)
        a.set(xlim=(0, 2000), xlabel="f (Hz)", ylabel="|X| (µm)",
              title=f"{labs[kk]} spectrum: non-harmonic ratio {sp['ratio']:.2f}")
        s = c["t"] > c["t"][-1] / 2
        pc = poincare(c["t"], c["xtpos"], c["ytpos"], c["omega"], nt)
        a = fig.add_subplot(gs[kk, 2])
        a.plot(c["xtpos"][s] * 1e6, c["ytpos"][s] * 1e6, color=cols[kk], alpha=0.3, lw=0.5)
        a.plot(pc["px"] * 1e6, pc["py"] * 1e6, "k.", ms=4)
        a.set(xlabel="$x_t$ (µm)", ylabel="$y_t$ (µm)",
              title=f"{labs[kk]} orbit (spread {pc['spread']:.2f})")
        a.set_aspect("equal", adjustable="datalim")
    a = fig.add_subplot(gs[2, :])
    for kk, c in enumerate(cuts):
        a.plot(c["t"], c["xtpos"] * 1e6, color=cols[kk], alpha=0.6, lw=0.5, label=labs[kk])
    a.set(xlabel="t (s)", ylabel="$x_t$ (µm)", title="Whole record: chatter grows, stable settles to a periodic response")
    a.legend()
    fig.suptitle(f"Dataset {n} at {cs['omega']:.0f} rpm: stable (b={cs['b']*1e3:.1f} mm) vs chatter (b={cc['b']*1e3:.1f} mm)")
    fig.savefig(FIG / "stable_vs_chatter.png", dpi=150)
    plt.close(fig)
    return int(cs["y"])


def fig_indicators(P, Gd, n=1):
    nt = int(P.loc[n, "nTeeth"])
    ratio, spread = [], []
    for y, om in zip(Gd["y"], Gd["omega"]):
        c = load_cut(n, int(y))
        ratio.append(cut_spectrum(c["xtpos"], c["fs"], nt * om / 60)["ratio"])
        spread.append(poincare(c["t"], c["xtpos"], c["ytpos"], om, nt)["spread"])
    lm, ch = np.log10(Gd["margin"].to_numpy()), Gd["chatter"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for a, v, yl in [(ax[0], np.array(ratio), "non-harmonic ratio"), (ax[1], np.array(spread), "once-per-tooth spread")]:
        a.scatter(lm[~ch], v[~ch], s=12, color=BLUE, label="stable")
        a.scatter(lm[ch], v[ch], s=12, color=ORANGE, label="chatter")
        a.axvline(0, ls="--", color="k", lw=0.8)
        a.set(xlabel="log$_{10}$(b/$b_{lim}$)", ylabel=yl)
        a.legend()
    fig.suptitle(f"Chatter indicators vs distance from boundary (DS {n}, {len(Gd)} cuts)")
    fig.savefig(FIG / "indicators.png", dpi=150)
    plt.close(fig)


def fig_noise_twins(y):
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), constrained_layout=True)
    for dsn, nz in [(1, 0), (61, 1), (91, 5)]:
        c = load_cut(dsn, y)
        win = c["t"] > c["t"][-1] - 0.02
        ax[0].plot(c["t"][win], c["xtpos"][win] * 1e6, lw=0.8, label=f"DS {dsn} ({nz} % noise)")
        sp = cut_spectrum(c["xtpos"], c["fs"], 1)
        ax[1].plot(sp["f"], 20 * np.log10(sp["A"] + np.finfo(float).eps), lw=0.6)
    ax[0].set(xlabel="t (s)", ylabel="$x_t$ (µm)", title="Last 20 ms of the same cut")
    ax[0].legend()
    ax[1].set(xlim=(0, c["fs"] / 2), xlabel="f (Hz)", ylabel="|X| (dB)", title="Spectrum: noise raises the floor")
    fig.suptitle("Noise twins")
    fig.savefig(FIG / "noise_twins.png", dpi=150)
    plt.close(fig)


def main():
    P = load_params()
    missing = [n for n in P["Dataset"] if not (MAT / f"Dataset {n}").is_dir()]
    if missing:
        raise SystemExit(
            f"eda.py needs the complete database: {len(missing)} of {len(P)} dataset folders are "
            f"missing from {MAT} (this package ships only Dataset 25).\n"
            "Download the database from Kaggle and put all 'Dataset N' folders in data/mat/ "
            "(see README, 'How to run'). Nothing was changed.")
    FIG.mkdir(exist_ok=True)
    G = load_index()
    G1 = G[G["Dataset"] == 1]
    fig_parameters(P)
    fig_class_balance(G)
    fig_lobes(G)
    y = fig_stable_vs_chatter(P, G1)
    fig_indicators(P, G1)
    fig_noise_twins(y)


if __name__ == "__main__":
    main()
