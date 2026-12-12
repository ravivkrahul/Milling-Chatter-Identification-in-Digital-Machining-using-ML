"""Model 2: physics-informed KNN (T. L. Schmitz, J. Manufacturing Processes 120, 2024).

A k-nearest-neighbour classifier is trained on a speed x depth grid labelled by the
stability formula. "Stair-step" test cuts at low speed then correct it: a stable test
marks every grid point at that speed or lower and that depth or shallower as stable,
and the classifier is retrained.

Run alone:  python model_knn.py   (Dataset 25, prints the tests)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.neighbors import KNeighborsClassifier

from data_io import RES, dataset_cuts, load_boundary, load_params
from physics import geometry, label_test_cut, simulate_cut


def physics_knn(P, n, n_tests=15, omega0=2000, d_omega=None, b0=1e-3, db=1e-3, k=5, verbose=True) -> dict:
    d_omega = 0.25 * omega0 if d_omega is None else d_omega          # 25 % of the start speed, as in the paper
    g = geometry(P, n)
    bo, bl = load_boundary(n)
    b_max = dataset_cuts(n)["b"].max()

    # 1. grid labelled by the formula, and the first classifier
    om = np.arange(g["omega_min"], g["omega_max"] + 1e-9, 50.0)
    bb = np.arange(1, int(round(b_max / 0.25e-3)) + 1) * 0.25e-3
    OM, BB = np.meshgrid(om, bb)
    Y0 = BB > interp1d(bo, bl, kind="linear", fill_value="extrapolate")(OM)    # True = unstable
    Xg = np.column_stack([OM.ravel(order="F"), BB.ravel(order="F") * 1e6])    # speed (rpm), depth (um)
    knn0 = KNeighborsClassifier(n_neighbors=k).fit(Xg, Y0.ravel(order="F"))

    # 2. stair-step tests on the true machine
    rows, O, b = [], float(omega0), b0
    for it in range(1, n_tests + 1):
        if O < g["omega_min"] - 1e-9:
            break
        unstable, ratio, _ = label_test_cut(g, simulate_cut(g, O, b))
        rows.append(dict(test=it, omega=O, b_mm=round(b * 1e3, 6), unstable=unstable, ratio=ratio))
        if verbose:
            print(f"  test {it:2d}: {O:6.0f} rpm  {b*1e3:5.1f} mm  {'U' if unstable else 'S'}")
        if unstable:
            O -= d_omega                                          # slower, same depth
        else:
            b += db                                               # deeper, same speed
            if b > b_max + 1e-12:
                O, b = O - d_omega, b_max
    tests = pd.DataFrame(rows)

    # 3. relabel below every stable test, add the test points, retrain
    Y = Y0.copy()
    for _, r in tests[~tests["unstable"]].iterrows():
        Y[(OM <= r["omega"] + 1e-9) & (BB <= r["b_mm"] * 1e-3 + 1e-12)] = False
    Xt = tests[["omega", "b_mm"]].to_numpy() * [1, 1e3]
    knn = KNeighborsClassifier(n_neighbors=k).fit(np.vstack([Xg, Xt]),
                                                   np.concatenate([Y.ravel(order="F"), tests["unstable"].to_numpy()]))
    return {"knn0": knn0, "knn": knn, "tests": tests, "grid_omega": om, "grid_b": bb}


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    K = physics_knn(load_params(), 25)
    K["tests"].to_csv(RES / "tests_knn.csv", index=False)
