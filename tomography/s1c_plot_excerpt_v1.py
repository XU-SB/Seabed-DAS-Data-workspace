#!/usr/bin/env python3
"""s1c_plot_excerpt_v1.py -- plot the shot gathers of an excerpt file with predicted
direct-water-wave times for two cable-position hypotheses.

Input : an excerpt written by s1c_export_excerpt_v2.py (geometry table inside).
Plot  : one panel per shot, band-passed, each trace normalised to its own maximum.
Curves: t = R(f + s) / vw - frac
          R     3-D distance from the shot (sea surface) to the channel at observed fibre f,
                placed at geometry-table row f + s (table lat / lon / water depth)
          vw    water velocity from muroto_paths (1.48 km/s)
          frac  sub-second file-start offset from SEG-Y bytes 169-172 (Active3 = 0.464 s)
        blue : s = 0     -- channel positions exactly as the geometry table gives them
        red  : s = 1.70  -- every channel 1.70 km further along the table (Stage 1-A result)
        No clock or constant is fitted: if a curve lies on the water wave, both its geometry
        and the time base are right; a curve that misses shows how far off that geometry is.
Output: study2_tomo/fig/excerpt_gathers_v1_<tag>_<stamp>.png
"""
import os
import sys
import argparse
import datetime as dt

import numpy as np
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
from muroto_paths import P, VW_KMS  # noqa: E402

P.use("study2")
ap = argparse.ArgumentParser(description="Plot excerpt gathers with predicted water-wave times.")
ap.add_argument("--excerpt", required=True)
ap.add_argument("--band", type=float, nargs=2, default=[3.0, 15.0])
ap.add_argument("--km", type=float, nargs=2, default=[12.0, 24.0])
ap.add_argument("--tmax", type=float, default=4.0)
ap.add_argument("--shifts", type=float, nargs="+", default=[0.0, 1.70], help="s values to draw, km")
ap.add_argument("--frac", type=float, default=0.464, help="session sub-second offset, s")
ap.add_argument("--ncol", type=int, default=3)
ap.add_argument("--tag", default="")
args = ap.parse_args()
VW = float(VW_KMS)
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")

Z = np.load(args.excerpt, allow_pickle=True)
o = np.argsort(Z["geo_fibre_km"].astype(float))
GF = Z["geo_fibre_km"].astype(float)[o]
GLA, GLO = Z["geo_lat"].astype(float)[o], Z["geo_lon"].astype(float)[o]
GZ = np.abs(Z["geo_depth_m"].astype(float)[o]) / 1000.0
A_, E2 = 6378.137, 0.00669437999014


def travel(fib, s, lat, lon):
    f = np.asarray(fib) + s
    la, lo = np.interp(f, GF, GLA), np.interp(f, GF, GLO)
    phm = np.radians((la + lat) / 2.0)
    w = 1.0 - E2 * np.sin(phm) ** 2
    M, N = A_ * (1.0 - E2) / w ** 1.5, A_ / np.sqrt(w)
    e, n = np.radians(lo - lon) * N * np.cos(phm), np.radians(la - lat) * M
    return np.sqrt(e ** 2 + n ** 2 + np.interp(f, GF, GZ) ** 2) / VW


n = int(Z["nshot"])
nr = int(np.ceil(n / args.ncol))
fig, axes = plt.subplots(nr, args.ncol, figsize=(7 * args.ncol, 5 * nr), squeeze=False)
colors = ["tab:blue", "tab:red", "tab:green", "tab:orange", "tab:purple"]
for k in range(n):
    meta = Z[f"meta_{k}"]
    fs, t0 = float(meta[5]), float(meta[4])
    lat, lon = float(meta[2]), float(meta[3])
    x = Z[f"data_{k}"].astype(np.float64) * Z[f"scale_{k}"].astype(np.float64)[:, None]
    sos = butter(4, [args.band[0] / (fs / 2), args.band[1] / (fs / 2)], btype="bandpass", output="sos")
    x = sosfiltfilt(sos, x, axis=1)
    t = t0 + np.arange(x.shape[1]) / fs
    fib = Z[f"fibre_{k}"].astype(float)
    m = (fib >= args.km[0]) & (fib <= args.km[1]) & ~Z[f"bad_{k}"].astype(bool)
    tm = (t >= 0.0) & (t <= args.tmax)
    xs = x[m][:, tm]
    xs = xs / (np.abs(xs).max(axis=1, keepdims=True) + 1e-20)
    ax = axes[k // args.ncol, k % args.ncol]
    ax.pcolormesh(fib[m], t[tm], xs.T, cmap="gray", vmin=-1, vmax=1, shading="nearest", rasterized=True)
    ff = np.arange(args.km[0], args.km[1], 0.01)
    for j, s in enumerate(args.shifts):
        ax.plot(ff, travel(ff, s, lat, lon) - args.frac, color=colors[j % len(colors)], lw=1.0,
                label=f"R/vw - {args.frac:.3f} s, s = {s:.2f} km")
    ax.set_xlim(*args.km)
    ax.set_ylim(args.tmax, 0)
    ax.set_title(f"{meta[0]}/{meta[1]}  {args.band[0]:g}-{args.band[1]:g} Hz, per-trace norm", fontsize=10)
    ax.set_xlabel("observed fibre km")
    ax.set_ylabel("s after header integer second")
    ax.legend(fontsize=8, loc="lower right")
for k in range(n, nr * args.ncol):
    axes[k // args.ncol, k % args.ncol].axis("off")
fig.suptitle("predicted direct water wave: no clock or constant fitted, only the header sub-second offset",
             fontsize=11)
fig.tight_layout()
out = P.fig(f"excerpt_gathers_v1{('_' + args.tag) if args.tag else ''}_{stamp}.png")
fig.savefig(out, dpi=100)
print(f"wrote {out}")
