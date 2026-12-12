"""Signal features that tell stable cutting from chatter."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_io import dataset_cuts, load_cut, mround


def cut_spectrum(x, fs, ftooth, steady_frac=0.5) -> dict:
    """Hann-windowed amplitude spectrum of the second half of a signal, and the share
    of energy away from DC and the tooth-passing harmonics (about 0 = stable, about 1 = chatter)."""
    x = np.asarray(x, float)
    x = x[len(x) - int(mround(steady_frac * len(x))):]
    x = x - x.mean()
    n = len(x)
    w = np.hanning(n)
    A = 2 * np.abs(np.fft.rfft(x * w)) / w.sum()
    f = np.arange(len(A)) * fs / n
    tol = max(3 * fs / n, 0.01 * ftooth)
    harm = np.abs(f - mround(f / ftooth) * ftooth) <= tol
    E = A ** 2
    return {"f": f, "A": A, "ratio": float(E[~harm].sum() / E.sum()),
            "f_peak": float(f[np.argmax(np.where(harm, 0.0, E))])}


def poincare(t, x, y, omega, n_teeth, steady_frac=0.5) -> dict:
    """Once-per-tooth samples of the tool orbit and their spread (0 = periodic/stable, about 1 = chatter)."""
    T = 60.0 / (n_teeth * omega)
    t0 = t[-1] - steady_frac * (t[-1] - t[0])
    ts = np.arange(t0, t[-1] + 1e-12, T)
    px, py = np.interp(ts, t, x), np.interp(ts, t, y)
    s = t >= t0
    spread = np.hypot(np.std(px, ddof=1), np.std(py, ddof=1)) / np.hypot(np.std(x[s], ddof=1), np.std(y[s], ddof=1))
    return {"px": px, "py": py, "t0": t0, "spread": float(spread)}


def signal_labels(n: int, P: pd.DataFrame, thresh=0.01) -> pd.DataFrame:
    """Every stored cut of dataset n, labelled from its own signal (ratio > thresh = chatter)."""
    C = dataset_cuts(n)
    nt = int(P.loc[n, "nTeeth"])
    ratio = []
    for y, om in zip(C["y"], C["omega"]):
        c = load_cut(n, y)
        ratio.append(cut_spectrum(c["xtpos"], c["fs"], nt * om / 60)["ratio"])
    C["ratio"] = ratio
    C["signalChatter"] = C["ratio"] > thresh
    return C
