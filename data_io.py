"""Paths and data loading for the Digital Machining Database subset in data/."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MAT = DATA / "mat"
XLSX = DATA / "Dataset descriptions.xlsx"
INDEX = DATA / "grid_index.csv"
UNIFORMS = DATA / "partition_uniforms_seed1.csv"
FIG = ROOT / "figures"
RES = ROOT / "results"

MODAL = ["fntx", "ktx", "zetatx", "fnty", "kty", "zetaty", "fnwx", "kwx", "zetawx", "fnwy", "kwy", "zetawy"]
TOOTH = ["beta", "tooth_angle", "RO"]


def mround(x):
    """Rounding with halves away from zero, as in the database's simulation (numpy rounds halves to even)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def load_params(xlsx: Path = XLSX) -> pd.DataFrame:
    """Inputs of every dataset, one row each.

    The spreadsheet stores a dataset as a block of rows (extra rows for extra
    vibration modes and one row per tooth); this collapses each block. Column
    'modes' holds an (nModes x 12) array; 'beta', 'tooth_angle' and 'RO' hold one
    value per tooth."""
    raw = pd.read_excel(xlsx)
    cols = []
    for c in raw.columns:
        c = c.split(" (")[0].strip().replace(" ", "_")
        cols.append({"Noise_std": "noise_pct", "Mode_number": "mode"}.get(c, c))
    raw.columns = cols
    raw = raw.apply(pd.to_numeric, errors="coerce")
    raw["Dataset"] = raw["Dataset"].ffill()
    rows = []
    for n, blk in raw.groupby("Dataset", sort=False):
        first = blk.iloc[0]
        r = {c: first[c] for c in raw.columns if c not in TOOTH + ["mode"]}
        modes = blk.loc[blk["mode"].notna(), MODAL].to_numpy(float)
        teeth = blk.loc[blk["tooth_angle"].notna(), TOOTH].to_numpy(float)
        r.update(Dataset=int(n), modes=modes, nModes=len(modes), nTeeth=len(teeth),
                 beta=teeth[:, 0], tooth_angle=teeth[:, 1], RO=teeth[:, 2])
        rows.append(r)
    return pd.DataFrame(rows).set_index("Dataset", drop=False)


def changed_vs_dataset1(P: pd.DataFrame) -> pd.Series:
    """Number of inputs that differ from Dataset 1 (the noise level is not counted)."""
    cols = [c for c in P.columns if c not in {"Dataset", "noise_pct"}]
    base = P.loc[1]

    def differs(a, b):
        a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
        if a.shape != b.shape:
            return True
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        a0, b0 = np.nan_to_num(a), np.nan_to_num(b)
        return bool(np.any((np.abs(a0 - b0) > 1e-9 * np.maximum(1, np.abs(b0))) & ~(nan_a & nan_b)) or np.any(nan_a != nan_b))

    return P.apply(lambda r: sum(differs(r[c], base[c]) for c in cols), axis=1)


def cut_file(n: int, y: int) -> Path:
    return MAT / f"Dataset {n}" / f"time{n}_{y}.mat"


def load_cut(n: int, y: int) -> dict:
    """One stored cut as 1-D arrays, plus t, dt, fs, omega (rpm) and b (m)."""
    m = loadmat(cut_file(n, y), squeeze_me=True)
    c = {k: np.asarray(v, float).ravel() for k, v in m.items() if not k.startswith("__")}
    c["t"] = c["time"] if "time" in c else c["timenew"]
    c["dt"] = float(np.median(np.diff(c["t"])))
    c["fs"] = 1.0 / c["dt"]
    c["omega"], c["b"] = float(c["omega"][0]), float(c["b"][0])
    return c


def load_boundary(n: int):
    """Stability boundary of dataset n: speeds (rpm) and limiting depths (m)."""
    m = loadmat(MAT / f"Dataset {n}" / f"stability_boundary{n}.mat", squeeze_me=True)
    return np.asarray(m["omega_vector"], float).ravel(), np.asarray(m["blim_vector"], float).ravel()


def dataset_cuts(n: int) -> pd.DataFrame:
    """Stored cuts of dataset n with the database label (chatter when b > b_lim)."""
    ys = sorted(int(p.stem.split("_")[1]) for p in (MAT / f"Dataset {n}").glob(f"time{n}_*.mat"))
    om, b = [], []
    for y in ys:
        m = loadmat(cut_file(n, y), squeeze_me=True, variable_names=["omega", "b"])
        om.append(float(m["omega"]))
        b.append(float(m["b"]))
    bo, bl = load_boundary(n)
    C = pd.DataFrame({"y": ys, "omega": om, "b": b, "blim": np.interp(om, bo, bl, left=np.nan, right=np.nan)})
    C["labelled"] = C["blim"].notna()
    C["chatter"] = C["labelled"] & (C["b"] > C["blim"])
    C["margin"] = C["b"] / C["blim"]
    return C


def load_index() -> pd.DataFrame:
    """Index of every cut in data/mat: speed, depth, b_lim, b/b_lim and label.

    Built from the cut files on first use (reading all 41,941 files of the full
    database takes several minutes) and saved to data/grid_index.csv."""
    sets = sorted(int(p.name.split()[1]) for p in MAT.glob("Dataset *") if p.is_dir())
    if INDEX.exists() and sorted(pd.read_csv(INDEX, usecols=["Dataset"])["Dataset"].unique()) != sets:
        INDEX.unlink()  # built from a different set of datasets: rebuild it
    if not INDEX.exists():
        print(f"  building the cut index from {len(sets)} datasets (first run only)...")
        parts = []
        for n in sets:
            C = dataset_cuts(n)
            C.insert(0, "Dataset", n)
            parts.append(C)
        pd.concat(parts, ignore_index=True).to_csv(INDEX, index=False)
    G = pd.read_csv(INDEX)
    G["labelled"], G["chatter"] = G["labelled"].astype(bool), G["chatter"].astype(bool)
    return G
