"""Milling physics: the time-domain simulation used for test cuts, and the
zero-order (Altintas-Budak 1995) stability boundary."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_io import mround
from features import cut_spectrum


def geometry(P: pd.DataFrame, n: int) -> dict:
    """All simulation inputs of dataset n in one dict."""
    r = P.loc[n]
    M = r["modes"]
    g = dict(n=n, d=r["d"], Nt=int(r["m"]), beta=np.deg2rad(r["beta"]), toothAngle=np.deg2rad(r["tooth_angle"]),
             RO=np.asarray(r["RO"], float), ud=r["ud"], a=r["a"], ft=r["ft_mean"],
             ktc=r["ktc"], knc=r["knc"], kte=r["kte"], kne=r["kne"], Cn=r["Cn"],
             tx=M[:, 0:3], ty=M[:, 3:6], wx=M[:, 6:9], wy=M[:, 9:12],
             omega_min=r["omega_min"], omega_max=r["omega_max"])
    ad = min(g["a"] / g["d"], 1.0)
    if g["ud"] == 1:                                   # up milling
        g["phiS"], g["phiE"] = 0.0, np.arccos(1 - 2 * ad)
    else:                                              # down milling
        g["phiS"], g["phiE"] = np.pi - np.arccos(1 - 2 * ad), np.pi
    return g


# -----------------------------------------------------------------------------
# Time-domain simulation (reproduces the stored cuts of the database)
# -----------------------------------------------------------------------------
def discretise(g, omega, b, dt=None) -> dict:
    """Steps per revolution, time step and axial slices, as in the database generator."""
    D = {}
    if dt is None:
        D["SR"] = int(mround(60 / (omega * g["Nt"]) / 8e-5) * g["Nt"])
        dt = 60 / (omega * D["SR"])
    else:
        D["SR"] = int(mround(60 / (omega * dt)))
    D["dt"], D["dphi"] = dt, 2 * np.pi / D["SR"]
    D["wrad"], D["v"] = omega * 2 * np.pi / 60, np.pi * g["d"] * omega / 60
    tb = np.max(np.tan(g["beta"]))
    if tb > 0:
        D["db"] = g["d"] * D["dphi"] / (2 * tb)       # one angular step of helix lag per slice
        D["nSl"] = max(1, int(mround(b / D["db"])))
    else:
        D["nSl"], D["db"] = 1, b
    D["bEff"] = D["nSl"] * D["db"]                     # depth actually simulated
    D["z"] = np.arange(D["nSl"]) * D["db"]
    return D


def _mck(M):
    """Mass, damping and stiffness of each mode (rows of [fn, k, zeta]; NaN rows skipped)."""
    M = M[~np.isnan(M).any(axis=1)]
    fn, k, z = M[:, 0], M[:, 1], M[:, 2]
    m = k / (2 * np.pi * fn) ** 2
    return m, 2 * z * np.sqrt(k * m), k


def simulate_cut(g, omega, b, n_rev=60, dt=None) -> dict:
    """Simulate one cut: regenerative chip thickness with surface memory, helix
    slices, mechanistic forces with process damping, and semi-implicit Euler
    integration of every tool and workpiece mode."""
    D = discretise(g, omega, b, dt)
    N = int(round(n_rev * D["SR"]))
    coef = np.array([g["ktc"], g["knc"], g["kte"], g["kne"], g["Cn"]])
    bodies = [_mck(g["tx"]), _mck(g["ty"]), _mck(g["wx"]), _mck(g["wy"])]
    q = [np.zeros((len(m), 2)) for m, _, _ in bodies]           # [position, velocity] of each mode
    SR, nSl, Nt = D["SR"], D["nSl"], g["Nt"]
    base = g["toothAngle"][None, :] - (2 * D["z"][:, None] / g["d"]) * np.tan(g["beta"])[None, :]
    rows = np.repeat(np.arange(nSl)[:, None], Nt, axis=1)
    surf = np.zeros((nSl, SR))                                   # surface left by earlier teeth
    RO = g["RO"][None, :]
    F, X = np.zeros((N, 2)), np.zeros((N, 4))
    xt = yt = xw = yw = vxt = vyt = vxw = vyw = 0.0
    phi0, dt, ft, db, v = D["wrad"] * D["dt"], D["dt"], g["ft"], D["db"], D["v"]
    for i in range(N):
        ph = np.mod(phi0 + D["wrad"] * i * dt + base, 2 * np.pi)
        idx = np.mod(mround(ph / D["dphi"]).astype(int), SR)
        s, c = np.sin(ph), np.cos(ph)
        inArc = (ph >= g["phiS"] - 1e-9) & (ph <= g["phiE"] + 1e-9)
        nn = (xt - xw) * s + (yt - yw) * c + RO
        h = ft * s + nn - surf[rows, idx]
        cut = inArc & (h >= -1e-12 * ft)
        miss = inArc & ~cut
        surf[rows[cut], idx[cut]] = nn[cut]
        surf[rows[miss], idx[miss]] -= ft * s[miss]             # missed pass: old surface recedes one feed
        if cut.any():
            hc, sc, cc = h[cut], s[cut], c[cut]
            pdamp = ((vxt - vxw) * sc + (vyt - vyw) * cc) / v
            Sx = db * np.array([-(hc * cc).sum(), -(hc * sc).sum(), -cc.sum(), -sc.sum(), -(pdamp * sc).sum()])
            Sy = db * np.array([(hc * sc).sum(), -(hc * cc).sum(), sc.sum(), -cc.sum(), -(pdamp * cc).sum()])
            Fx, Fy = Sx @ coef, Sy @ coef
        else:
            Fx = Fy = 0.0
        F[i] = Fx, Fy
        out = []
        for (m, cdamp, k), qq, f in zip(bodies, q, (Fx, Fy, -Fx, -Fy)):
            acc = (f - cdamp * qq[:, 1] - k * qq[:, 0]) / m
            qq[:, 1] += acc * dt
            qq[:, 0] += qq[:, 1] * dt
            out.append((qq[:, 0].sum(), qq[:, 1].sum()))
        (xt, vxt), (yt, vyt), (xw, vxw), (yw, vyw) = out
        X[i] = xt, yt, xw, yw
    return {"t": np.arange(N) * dt, "dt": dt, "fs": 1 / dt, "omega": omega, "b": b, "D": D,
            "Forcex": F[:, 0], "Forcey": F[:, 1], "xtpos": X[:, 0], "ytpos": X[:, 1], "xwpos": X[:, 2], "ywpos": X[:, 3]}


def label_test_cut(g, c) -> tuple[bool, float, float]:
    """Result of a simulated test cut from its spectrum: (chatter?, energy ratio, chatter frequency)."""
    sp = cut_spectrum(c["xtpos"], c["fs"], g["Nt"] * c["omega"] / 60)
    return sp["ratio"] > 0.01, sp["ratio"], sp["f_peak"]


# -----------------------------------------------------------------------------
# Zero-order stability boundary
# -----------------------------------------------------------------------------
def _frf(fn, k, z, w):
    G = 0
    for j in range(fn.shape[1]):
        r = w[None, :] / (2 * np.pi * fn[:, j:j + 1])
        G = G + (1 / k[:, j:j + 1]) / (1 - r ** 2 + 2j * z[:, j:j + 1] * r)
    return G


def zoa_lobes(fn, k, z, ktc, knc, g, omega, n_f=2000, f_range=None, chunk=500) -> np.ndarray:
    """Limiting depth b_lim (m) for every sample at every spindle speed.

    fn, k, z: (nS x nModes) tool modes, the same in x and y; ktc, knc: (nS,).
    Workpiece modes, teeth and immersion come from g. Returns nS x len(omega),
    inf where no lobe crosses that speed."""
    fn, k, z = (np.atleast_2d(np.asarray(a, float)) for a in (fn, k, z))
    ktc, knc = np.atleast_1d(np.asarray(ktc, float)), np.atleast_1d(np.asarray(knc, float))
    omega = np.atleast_1d(np.asarray(omega, float))
    if f_range is None:
        f_range = (0.5 * fn.min(), 1.8 * fn.max())
    w = 2 * np.pi * np.linspace(f_range[0], f_range[1], n_f)
    wx = g["wx"][~np.isnan(g["wx"]).any(axis=1)]
    wy = g["wy"][~np.isnan(g["wy"]).any(axis=1)]
    Gwx = _frf(wx[None, :, 0], wx[None, :, 1], wx[None, :, 2], w)
    Gwy = _frf(wy[None, :, 0], wy[None, :, 1], wy[None, :, 2], w)

    def directional(p, Kr):
        return (0.5 * (np.cos(2 * p) - 2 * Kr * p + Kr * np.sin(2 * p)),
                0.5 * (-np.sin(2 * p) - 2 * p + Kr * np.cos(2 * p)),
                0.5 * (-np.sin(2 * p) + 2 * p + Kr * np.cos(2 * p)),
                0.5 * (-np.cos(2 * p) - 2 * Kr * p - Kr * np.sin(2 * p)))

    out = np.full((len(ktc), len(omega)), np.inf)
    for s0 in range(0, len(ktc), chunk):
        sl = slice(s0, s0 + chunk)
        Kr = (knc[sl] / ktc[sl])[:, None]
        axx, axy, ayx, ayy = (a1 - a0 for a1, a0 in zip(directional(g["phiE"], Kr), directional(g["phiS"], Kr)))
        G = _frf(fn[sl], k[sl], z[sl], w)
        Gxx, Gyy = G + Gwx, G + Gwy
        m11, m12, m21, m22 = axx * Gxx, axy * Gyy, ayx * Gxx, ayy * Gyy
        tr, de = m11 + m22, m11 * m22 - m12 * m21
        sq = np.sqrt(tr ** 2 / 4 - de)
        Lam = -1 / np.stack([tr / 2 + sq, tr / 2 - sq], axis=2)     # eigenvalues
        LR, LI = Lam.real, Lam.imag
        with np.errstate(divide="ignore", invalid="ignore"):
            kap = LI / LR
            a = -2 * np.pi * LR * (1 + kap ** 2) / (g["Nt"] * ktc[sl][:, None, None])
        eps = np.pi - 2 * np.arctan(kap)                          # phase between waves
        valid = (LR < 0) & np.isfinite(a)
        v2 = valid[:, :-1] & valid[:, 1:]
        a1, a2 = a[:, :-1], a[:, 1:]
        for j, om in enumerate(omega):
            T = 60 / (g["Nt"] * om)                               # tooth period
            q = (w[None, :, None] * T - eps) / (2 * np.pi)        # lobe number; boundary where it is a whole number
            q1, q2 = q[:, :-1], q[:, 1:]
            lo, hi = np.minimum(q1, q2), np.maximum(q1, q2)
            m = np.floor(hi)
            cross = (m >= lo) & (m >= 0) & (m > np.floor(lo) - 1) & (np.floor(q1) != np.floor(q2)) & v2
            with np.errstate(divide="ignore", invalid="ignore"):
                aa = a1 + (m - q1) / (q2 - q1) * (a2 - a1)
            out[sl, j] = np.where(cross, aa, np.inf).min(axis=(1, 2))
    return out
