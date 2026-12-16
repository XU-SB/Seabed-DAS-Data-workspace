#!/usr/bin/env python3
"""s1c_export_excerpt_v1.py -- Study 2, Stage 1-A: export small shot-gather excerpts
so the water-wave picker can be developed against REAL data off the workstation.

Why: v6, v7 and v8 each failed on MR01/1699 at the seed, each time on a different
phase (later strong phase, sediment refraction, then an onset at +0.560 s that is
about 0.5 s earlier than the direct water wave can arrive at the apex).  Fixing the
picker blind, one round trip per guess, is too slow.

What it writes (one file per run, a few MB per shot):
  study2_tomo/out/csg_excerpt_v1_<tag>_<stamp>.npz
    for each shot k:  data_k   float16 (ntrace, nt), band-passed --band, decimated
                      scale_k  float32 (ntrace,) per-trace max |amplitude| (data_k = x / scale_k)
                      fibre_k  float64 (ntrace,)  observed fibre km, sorted
                      bad_k    bool    (ntrace,)  filled | still_bad | dead
                      meta_k   [line, shot, shot_lat, shot_lon, t0_s, fs_out, rms_residual_db]
    geometry: geo_fibre_km, geo_lat, geo_lon, geo_depth_m (whole table, 0-50 km)
  Nothing is overwritten; read-only on the caches.
"""
import os
import sys
import argparse
import datetime as dt

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
from muroto_paths import P  # noqa: E402

P.use("study2")
ap = argparse.ArgumentParser(description="Export small band-passed gather excerpts (read-only).")
ap.add_argument("--shots", nargs="+", required=True, help="LINE:SHOT ...")
ap.add_argument("--cache-tag", default="p30full")
ap.add_argument("--win-km", type=float, nargs=2, default=[10.0, 26.0])
ap.add_argument("--twin", type=float, nargs=2, default=[-1.0, 6.0], help="s after shot-table time")
ap.add_argument("--band", type=float, nargs=2, default=[2.0, 40.0], help="Hz, wide; re-filter later")
ap.add_argument("--fs-out", type=float, default=125.0)
ap.add_argument("--tag", default="")
args = ap.parse_args()
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")

out = {}
g = np.genfromtxt(P.require(P.geometry("muroto_das_channel_geometry.csv")),
                  delimiter=",", names=True, dtype=None, encoding="utf-8")
out["geo_fibre_km"] = g["fibre_km"].astype(float)
out["geo_lat"] = g["lat"].astype(float)
out["geo_lon"] = g["lon"].astype(float)
out["geo_depth_m"] = g["depth_m"].astype(float)

for k, spec in enumerate(args.shots):
    line, shot = spec.split(":")
    path = P.csg(line, int(shot))
    if args.cache_tag:
        path = path.replace(".npz", f"_{args.cache_tag}.npz")
    z = np.load(P.require(path), allow_pickle=True)
    fib = np.asarray(z["fibre_km"], float)
    srt = np.argsort(fib)
    fib = fib[srt]
    bad = (z["filled"] | z["still_bad"] | z["dead"])[srt]
    fs, t0 = float(z["fs"]), float(z["t0_s"])
    m = (fib >= args.win_km[0]) & (fib <= args.win_km[1])
    i0 = max(int(np.floor((args.twin[0] - t0) * fs)), 0)
    i1 = min(int(np.ceil((args.twin[1] - t0) * fs)) + 1, z["data"].shape[1])
    pad = int(round(1.0 * fs))                       # filter edge padding
    a0, a1 = max(i0 - pad, 0), min(i1 + pad, z["data"].shape[1])
    d = z["data"][srt][m, a0:a1].astype(np.float64)
    sos = butter(4, [args.band[0] / (fs / 2), min(args.band[1] / (fs / 2), 0.95)], btype="bandpass", output="sos")
    x = sosfiltfilt(sos, d, axis=1)[:, i0 - a0:i1 - a0]
    q = max(int(round(fs / args.fs_out)), 1)
    x = x[:, ::q]
    fs_out = fs / q
    t_first = t0 + i0 / fs
    sc = np.abs(x).max(axis=1)
    sc[sc == 0] = 1.0
    out[f"data_{k}"] = (x / sc[:, None]).astype(np.float16)
    out[f"scale_{k}"] = sc.astype(np.float32)
    out[f"fibre_{k}"] = fib[m]
    out[f"bad_{k}"] = bad[m]
    rms = float(z["rms_residual_db"]) if "rms_residual_db" in z.files else np.nan
    out[f"meta_{k}"] = np.array([line, shot, float(z["shot_lat"]), float(z["shot_lon"]),
                                 t_first, fs_out, rms], dtype=object)
    print(f"{spec}: {m.sum()} traces {fib[m].min():.2f}-{fib[m].max():.2f} km, "
          f"{x.shape[1]} samples at {fs_out:.0f} Hz from {t_first:+.3f} s, {bad[m].sum()} flagged bad")

tagp = f"{len(args.shots)}shots_{args.win_km[0]:.0f}-{args.win_km[1]:.0f}km{('_' + args.tag) if args.tag else ''}"
fn = P.out(f"csg_excerpt_v1_{tagp}_{stamp}.npz")
np.savez_compressed(fn, nshot=len(args.shots), **out)
print(f"wrote {fn}  ({os.path.getsize(fn)/1e6:.1f} MB)")
