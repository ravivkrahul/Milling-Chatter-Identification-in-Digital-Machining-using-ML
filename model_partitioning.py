"""Model 1: sample partitioning (T. L. Schmitz, ASPE Annual Meeting 2024).

10,000 parameter sets between 0.9 and 1.3 times the nominal values, a zero-order
stability map for each, test points chosen by maximum material removal (after a
stable test) or by the chatter frequency (after a chatter test), and after every
test only the maps that agree are kept.

Run alone:  python model_partitioning.py   (Dataset 25, prints the tests)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from data_io import RES, UNIFORMS, load_params
from physics import discretise, geometry, label_test_cut, simulate_cut, zoa_lobes


def sample_partition(P, n, n_tests=15, n_samples=10_000, n_om=201, n_f=1500, uniforms=None, verbose=True) -> dict:
    g = geometry(P, n)
    assert g["tx"].shape[0] == 1, "single-mode tools only"
    omG = np.linspace(g["omega_min"], g["omega_max"], n_om)
    truth = np.array([g["tx"][0, 0], g["tx"][0, 1], g["tx"][0, 2], g["ktc"], g["knc"]])   # fn, k, zeta, ktc, knc
    U = uniforms if uniforms is not None else np.random.default_rng(1).random((n_samples, 5))
    Xs = truth * (0.9 + 0.4 * U[:n_samples])
    fR = (0.5 * truth[0] * 0.9, 1.8 * truth[0] * 1.3)

    def lobes(Xp, om):
        return zoa_lobes(Xp[:, [0]], Xp[:, [1]], Xp[:, [2]], Xp[:, 3], Xp[:, 4], g, om, n_f, fR)

    t0 = time.time()
    BL = lobes(Xs, omG)                                           # 10,000 maps
    if verbose:
        print(f"  {n_samples} stability maps x {n_om} speeds in {time.time() - t0:.0f} s")
    alive = np.ones(n_samples, bool)
    rows, prev_unstable, fc = [], False, np.nan
    for it in range(1, n_tests + 1):
        # choose the test point
        if not prev_unstable:
            om = omG[np.argmax(BL[alive].mean(axis=0) * omG)]     # max expected material removal
        else:
            om, jj = 60 * fc / g["Nt"], 1                          # tooth frequency = chatter frequency
            while om / jj > g["omega_max"]:
                jj += 1
            om = max(om / jj, g["omega_min"])
        idx = np.flatnonzero(alive)
        bS = lobes(Xs[idx], om)[:, 0]
        b = bS[np.isfinite(bS)].mean()                            # mean remaining limit at this speed
        # run the test with finer slices than the database rule, so it runs at depth b
        dbT = min(1e-4, 0.02 * b)
        dphiT = 2 * np.max(np.tan(g["beta"])) * dbT / g["d"]
        SR = max(discretise(g, om, b)["SR"], g["Nt"] * int(np.ceil(2 * np.pi / (dphiT * g["Nt"]))))
        c = simulate_cut(g, om, b, dt=60 / (om * SR))
        bEff = c["D"]["bEff"]
        unstable, ratio, fc = label_test_cut(g, c)
        # partition: keep the maps that agree with the result
        keep = bS < bEff if unstable else bS > bEff
        if keep.any():
            alive[idx[~keep]] = False
        prev_unstable = unstable
        rows.append(dict(test=it, omega=om, b_mm=bEff * 1e3, result="U" if unstable else "S",
                         ratio=ratio, fc=fc if unstable else np.nan, remaining=int(alive.sum())))
        if verbose:
            print(f"  test {it:2d}: {om:6.0f} rpm  {bEff*1e3:6.3f} mm  {rows[-1]['result']}  remaining {alive.sum():5d}")
        if alive.sum() <= 1:
            break
    est = Xs[alive].mean(axis=0)
    return {"omG": omG, "BLfinal": BL[alive], "tests": pd.DataFrame(rows),
            "pct_error": pd.Series(100 * (est - truth) / truth, index=["fn", "k", "zeta", "ktc", "knc"])}


def load_uniforms():
    """The saved random draws used for the report, so the results match exactly."""
    return np.loadtxt(UNIFORMS, delimiter=",") if UNIFORMS.exists() else None


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    S = sample_partition(load_params(), 25, uniforms=load_uniforms())
    S["tests"].to_csv(RES / "tests_partition.csv", index=False)
    print("Parameter errors of the final map (%):", S["pct_error"].round(1).to_dict())
