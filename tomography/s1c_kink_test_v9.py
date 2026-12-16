#!/usr/bin/env python3
"""s1c_kink_test_v9.py -- Study 2, Stage 1-A: where is the 18.10 km table bend on the fibre axis?

  (a) fibre-distance shift s ~ 1.70 km -> the bend appears at observed fibre ~16.40 km
  (b) fibre distance right, route wrong -> the bend appears at observed fibre 18.10 km
Everything here is clock-independent: a constant time error shifts t(f) and changes neither
a slope, nor a slope jump, nor an amplitude.

Input: ONLY the excerpt written by s1c_export_excerpt_v2.py (11 MR01 shots 1690-1700,
10-26 km, 125 Hz, geometry table inside).  Deterministic: the same file gives the same
numbers on any machine.

Developed and checked on the real excerpt csg_excerpt_v2_11shots_10-26km_mr01x11_20261216_1646.npz.
What the real data showed and why the picker is built this way:
  - the direct water wave is clean and continuous over 10-23 km in all 11 shots;
  - a weak precursor ~0.1-0.2 s ahead of it (what v7 picked) and stronger later phases at
    2.2-2.4 s (what v6 locked on) rule out any per-trace threshold picker;
  - the water wave is a multi-cycle train, so per-trace picks hop between cycles (steps of
    ~1 period); only continuity tracking keeps one cycle;
  - in every shot a zone at observed fibre ~16.5-17.5 km is disrupted (gaps, weak signal,
    time steps), fixed on the fibre axis.
Picker: continuity tracking (v3 logic) in --band, from two seeds:
  L: seed in --seed-left, tracked towards larger fibre, used for the 16.40 test
  R: seed in --seed-right, tracked towards smaller fibre, used for the 18.10 test
  Seed time = model-free guide (first envelope peak >= 0.3 x trace max in --guide-band,
  31-channel running median); seed channel = the one most coherent with its neighbours.
  Each step: lag search +/- (df/vw x 1.05 + 1 sample) around the previous pick, stack of the
  last 5 kept segments as reference, kept if cc >= --ccmin.
Tests:
  T1 hinge (pre-registered rule, unchanged since 2026-12-16 13:30):
     t = cubic(f - fb) + J max(f - fb, 0) over fb +/- 0.5 km; L track (f <= 16.9) at 16.40,
     R track (f >= 17.6) at 18.10.  Control: the same fit on geometry times for s = 0 / 1.70 at
     the same pick positions plus noise at the residual level.  Empirical J noise: 1.4826 x MAD
     of the data J scan over --quiet-left (L) / --quiet-right (R).
     SUPPORTS: control OK (|J_pred| > 4 noise), same sign, |J| > 0.5 |J_pred|, max |J| within
     0.6 km lies within 0.15 km.  REJECTS: control OK and |J| < 0.25 |J_pred|.
  T2 slope profile: local slope dt/df (0.2 km windows) of each track compared with the
     geometry slope for s on a grid; best s and rms misfit, separately on --fit-left and
     --fit-right.  A constant shift gives the same s on both sides of the bend.
  T3 directivity (weak): correlation of the observed water-wave amplitude (log10, 0.1 km
     median) with (u.e)^2 / R predicted for s = 0 and s = 1.70, 13-21 km.

Outputs (study2 out/ and fig/):
  kink_picks_v9_<tag>.csv      every channel, both tracks
  kink_summary_v9_<tag>.csv    one row per shot, all T1/T2/T3 numbers
  kink_gather_v9_<tag>.png     gathers with both tracks
  kink_slope_v9_<tag>.png      slope profiles with s = 0 / 1.0 / 1.70
  kink_decision_v9_<tag>.png   T1 J vs predicted at 16.40 and 18.10; T2 best s left / right
"""
import os
import sys
import csv
import argparse
import datetime as dt

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
from muroto_paths import P, VW_KMS  # noqa: E402

P.use("study2")
ap = argparse.ArgumentParser(description="Bend position on the fibre axis (v9).")
ap.add_argument("--excerpt", required=True, help="csg_excerpt_v2_*.npz")
ap.add_argument("--band", type=float, nargs=2, default=[3.0, 15.0], help="Hz, tracking band")
ap.add_argument("--guide-band", type=float, nargs=2, default=[1.5, 4.0], help="Hz, seed guide band")
ap.add_argument("--up", type=int, default=4)
ap.add_argument("--seed-left", type=float, nargs=2, default=[13.8, 14.6])
ap.add_argument("--seed-right", type=float, nargs=2, default=[19.0, 20.0])
ap.add_argument("--stop-left", type=float, default=17.6, help="L track stops beyond this km")
ap.add_argument("--stop-right", type=float, default=16.9, help="R track stops below this km")
ap.add_argument("--use-left-max", type=float, default=16.9, help="L picks used for 16.40 up to this km")
ap.add_argument("--use-right-min", type=float, default=17.6, help="R picks used for 18.10 from this km")
ap.add_argument("--ccmin", type=float, default=0.7)
ap.add_argument("--hw", type=float, default=0.5)
ap.add_argument("--minfrac", type=float, default=0.35)
ap.add_argument("--kinks", type=float, nargs=2, default=[16.40, 18.10])
ap.add_argument("--s-alt", type=float, default=1.70)
ap.add_argument("--quiet-left", type=float, nargs=2, default=[14.4, 15.8])
ap.add_argument("--quiet-right", type=float, nargs=2, default=[18.7, 19.6])
ap.add_argument("--fit-left", type=float, nargs=2, default=[14.2, 16.6])
ap.add_argument("--fit-right", type=float, nargs=2, default=[17.5, 20.0])
ap.add_argument("--seed", type=int, default=9)
ap.add_argument("--tag", default="")
args = ap.parse_args()
VW = float(VW_KMS)
DF = 0.01
KA, KB = args.kinks
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
rng = np.random.default_rng(args.seed)

Z = np.load(args.excerpt, allow_pickle=True)
o = np.argsort(Z["geo_fibre_km"].astype(float))
GF = Z["geo_fibre_km"].astype(float)[o]
GLA, GLO = Z["geo_lat"].astype(float)[o], Z["geo_lon"].astype(float)[o]
GZ = np.abs(Z["geo_depth_m"].astype(float)[o]) / 1000.0
A_, E2 = 6378.137, 0.00669437999014


def enu(lat, lon, lat0, lon0):
    phm = np.radians((np.asarray(lat) + lat0) / 2.0)
    w = 1.0 - E2 * np.sin(phm) ** 2
    M, N = A_ * (1.0 - E2) / w ** 1.5, A_ / np.sqrt(w)
    return np.radians(np.asarray(lon) - lon0) * N * np.cos(phm), np.radians(np.asarray(lat) - lat0) * M


def travel(fib, s, lat, lon):
    f = np.asarray(fib) + s
    e, n = enu(np.interp(f, GF, GLA), np.interp(f, GF, GLO), lat, lon)
    return np.sqrt(e ** 2 + n ** 2 + np.interp(f, GF, GZ) ** 2) / VW


def directivity(fib, s, lat, lon):
    f = np.asarray(fib) + s
    e, n = enu(np.interp(f, GF, GLA), np.interp(f, GF, GLO), lat, lon)
    zz = np.interp(f, GF, GZ)
    R = np.sqrt(e ** 2 + n ** 2 + zz ** 2)
    e2, n2 = enu(np.interp(f + 0.01, GF, GLA), np.interp(f + 0.01, GF, GLO), lat, lon)
    te, tn = e2 - e, n2 - n
    tl = np.hypot(te, tn) + 1e-12
    return ((e * te + n * tn) / tl / R) ** 2 / R


def run_median(v, n):
    h = n // 2
    out = np.full(v.size, np.nan)
    for i in range(v.size):
        w = v[max(0, i - h):i + h + 1]
        w = w[np.isfinite(w)]
        if w.size >= 3:
            out[i] = np.median(w)
    return out


def load(k):
    meta = Z[f"meta_{k}"]
    fs, t_first = float(meta[5]), float(meta[4])
    x0 = Z[f"data_{k}"].astype(np.float64) * Z[f"scale_{k}"].astype(np.float64)[:, None]

    def bp(lohi):
        sos = butter(4, [lohi[0] / (fs / 2), lohi[1] / (fs / 2)], btype="bandpass", output="sos")
        return resample_poly(sosfiltfilt(sos, x0, axis=1), args.up, 1, axis=1)
    x, xg = bp(args.band), bp(args.guide_band)
    fsu = fs * args.up
    return dict(line=str(meta[0]), shot=int(meta[1]), lat=float(meta[2]), lon=float(meta[3]),
                fib=Z[f"fibre_{k}"].astype(float), good=~Z[f"bad_{k}"].astype(bool),
                x=x, xg=xg, fs=fsu, t=t_first + np.arange(x.shape[1]) / fsu)


def guide(S):
    t, xg, good = S["t"], S["xg"], S["good"]
    w = (t >= 0.0) & (t <= 6.0)
    env = np.abs(hilbert(xg[:, w], axis=1))
    tw = t[w]
    mx = env.max(axis=1)
    pk = (env[:, 1:-1] >= env[:, :-2]) & (env[:, 1:-1] > env[:, 2:])
    p0 = np.full(env.shape[0], np.nan)
    for i in range(env.shape[0]):
        j = np.flatnonzero(pk[i] & (env[i, 1:-1] >= 0.3 * mx[i]))
        if j.size:
            p0[i] = tw[j[0] + 1]
    p0[~good] = np.nan
    return run_median(p0, 31)


def segm(S, i, tc, n1, n2):
    k = int(round((tc - S["t"][0]) * S["fs"]))
    if k - n1 < 0 or k + n2 > S["x"].shape[1]:
        return None
    s = S["x"][i, k - n1:k + n2] - S["x"][i, k - n1:k + n2].mean()
    nrm = np.linalg.norm(s)
    return s / nrm if nrm > 0 else None


def seed_channel(S, g, rng_km, n1, n2):
    fib, good = S["fib"], S["good"]
    best = (-2.0, None)
    for i in np.flatnonzero((fib >= rng_km[0]) & (fib <= rng_km[1]) & good & np.isfinite(g)):
        nb = [j for j in range(i - 5, i + 6) if j != i and 0 <= j < fib.size and good[j] and np.isfinite(g[j])]
        if len(nb) < 6:
            continue
        segs = [segm(S, j, g[j], n1, n2) for j in nb]
        segs = [s for s in segs if s is not None]
        si = segm(S, i, g[i], n1, n2)
        if si is None or len(segs) < 6:
            continue
        r = np.mean(segs, axis=0)
        c = si @ (r / np.linalg.norm(r))
        if c > best[0]:
            best = (c, i)
    return best[1], best[0]


def track(S, seed, pseed, step, stop_at, n1, n2):
    fib, good, fs = S["fib"], S["good"], S["fs"]
    out = {}
    st = [segm(S, seed, pseed, n1, n2)]
    kf, kp = [fib[seed]], [pseed]
    pi, pp, low = seed, pseed, 0
    i = seed + step
    reason = "end of excerpt"
    while 0 <= i < fib.size:
        if (fib[i] - stop_at) * step > 0:
            reason = f"reached {stop_at} km"
            break
        if not good[i]:
            i += step
            continue
        gap = abs(fib[i] - fib[pi])
        if gap > 0.3:
            reason = f"gap {gap:.2f} km at {fib[pi]:.2f}"
            break
        ref = np.mean(st[-5:], axis=0)
        ref = ref / np.linalg.norm(ref)
        if gap <= 0.015:
            c0, half = pp, gap / VW * 1.05 + 1.0 / fs
        else:
            sl = np.polyfit(kf[-20:], kp[-20:], 1)[0] if len(kf) >= 10 else 0.0
            c0, half = pp + float(np.clip(sl, -1 / VW, 1 / VW)) * (fib[i] - fib[pi]), 0.012
        L = np.arange(-int(np.ceil(half * fs)), int(np.ceil(half * fs)) + 1)
        c = np.full(L.size, -2.0)
        for q, l in enumerate(L):
            s = segm(S, i, c0 + l / fs, n1, n2)
            if s is not None:
                c[q] = s @ ref
        q = int(np.argmax(c))
        if c[q] < -1.5:
            reason = f"time window edge at {fib[i]:.2f}"
            break
        d = 0.0
        if 0 < q < L.size - 1:
            den = c[q - 1] - 2 * c[q] + c[q + 1]
            if den < 0:
                d = 0.5 * (c[q - 1] - c[q + 1]) / den
        p = c0 + (L[q] + d) / fs
        out[i] = (p, float(c[q]))
        if c[q] >= args.ccmin:
            s = segm(S, i, p, n1, n2)
            if s is not None:
                st.append(s)
            kf.append(fib[i])
            kp.append(p)
        if c[q] < 0.5:
            low += 1
            if low >= 15:
                reason = f"15 weak channels ending at {fib[i]:.2f}"
                break
        else:
            low = 0
        pi, pp = i, p
        i += step
    return out, reason


def hinge(f, t, fb):
    xx = f - fb
    Lm, Rm = (xx < 0) & (xx >= -args.hw), (xx >= 0) & (xx <= args.hw)
    if Lm.sum() < args.minfrac * args.hw / DF or Rm.sum() < args.minfrac * args.hw / DF:
        return np.nan, np.nan
    m = Lm | Rm
    xx, y = xx[m], t[m]
    A = np.column_stack([np.ones_like(xx), xx, xx ** 2, xx ** 3, np.maximum(xx, 0)])
    co, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ co
    return co[4], np.sqrt(r @ r / max(len(y) - 5, 1))


def scan(f, t, lo, hi):
    g = np.round(np.arange(lo, hi + 1e-9, DF), 3)
    if g.size == 0:
        return g, np.array([])
    r = np.array([hinge(f, t, x) for x in g])
    return g, r[:, 0]


def local_slope(f, t, w=0.1, step=0.02):
    c, s = [], []
    if f.size < 13:
        return np.array(c), np.array(s)
    for x in np.arange(f.min() + w, f.max() - w, step):
        m = np.abs(f - x) <= w
        if m.sum() > 12:
            c.append(x)
            s.append(np.polyfit(f[m], t[m], 1)[0])
    return np.array(c), np.array(s)


SGRID = np.round(np.arange(-0.5, 2.501, 0.02), 2)


def slope_fit(c, s, lat, lon):
    if c.size < 10:
        return np.nan, np.nan, np.nan, np.nan
    mis = []
    for sv in SGRID:
        tp = travel(np.r_[c - 0.005, c + 0.005], sv, lat, lon)
        mis.append(np.sqrt(np.mean((s - (tp[c.size:] - tp[:c.size]) / 0.01) ** 2)))
    mis = np.array(mis)
    ib = int(np.argmin(mis))
    i0 = int(np.argmin(np.abs(SGRID - 0.0)))
    i1 = int(np.argmin(np.abs(SGRID - args.s_alt)))
    return SGRID[ib], mis[ib], mis[i0], mis[i1]


rows, keep = [], []
for k in range(int(Z["nshot"])):
    S = load(k)
    n1_, n2_ = int(round(0.05 * S["fs"])), int(round(0.25 * S["fs"]))
    g = guide(S)
    tracks, info = {}, {}
    for name, rk, step, stop in (("L", args.seed_left, +1, args.stop_left),
                                 ("R", args.seed_right, -1, args.stop_right)):
        sd, csd = seed_channel(S, g, rk, n1_, n2_)
        out, reason = track(S, sd, g[sd], step, stop, n1_, n2_)
        idx = np.array(sorted(out), dtype=int)
        p = np.array([out[i][0] for i in idx])
        c = np.array([out[i][1] for i in idx])
        kp = c >= args.ccmin
        f = np.r_[S["fib"][sd], S["fib"][idx[kp]]]
        t = np.r_[g[sd], p[kp]]
        o_ = np.argsort(f)
        tracks[name] = (f[o_], t[o_], idx, p, c)
        info[name] = (S["fib"][sd], csd, reason)
    row = dict(line=S["line"], shot=S["shot"],
               seedL_km=round(info["L"][0], 3), stopL=info["L"][2],
               seedR_km=round(info["R"][0], 3), stopR=info["R"][2],
               nL=int(tracks["L"][0].size), nR=int(tracks["R"][0].size))
    # ---- T1 hinge
    for hyp, kk, name, lim, quiet, s_true in (("a", KA, "L", (None, args.use_left_max), args.quiet_left, args.s_alt),
                                              ("b", KB, "R", (args.use_right_min, None), args.quiet_right, 0.0)):
        f, t = tracks[name][0], tracks[name][1]
        m = np.ones(f.size, bool)
        if lim[0] is not None:
            m &= f >= lim[0]
        if lim[1] is not None:
            m &= f <= lim[1]
        f, t = f[m], t[m]
        jd, rs = hinge(f, t, kk)
        gq, Jq = scan(f, t, *quiet)
        Jq = Jq[np.isfinite(Jq)]
        ne = 1.4826 * np.median(np.abs(Jq - np.median(Jq))) if Jq.size > 20 else np.nan
        sig = rs if np.isfinite(rs) else 0.003
        jp, _ = hinge(f, travel(f, s_true, S["lat"], S["lon"]) + rng.normal(0, sig, f.size), kk)
        jo, _ = hinge(f, travel(f, args.s_alt if s_true == 0.0 else 0.0, S["lat"], S["lon"])
                      + rng.normal(0, sig, f.size), kk)
        gl, Jl = scan(f, t, kk - 0.6, kk + 0.6)
        okl = np.isfinite(Jl)
        loc = gl[okl][np.argmax(np.abs(Jl[okl]))] if okl.any() else np.nan
        ctrl = bool(np.isfinite(jp) and np.isfinite(ne) and abs(jp) > 4 * ne)
        if not ctrl or not np.isfinite(jd):
            v = "not counted"
        elif np.sign(jd) == np.sign(jp) and abs(jd) > 0.5 * abs(jp) and abs(loc - kk) <= 0.15:
            v = "SUPPORTS"
        elif abs(jd) < 0.25 * abs(jp):
            v = "REJECTS"
        else:
            v = "inconclusive"
        row.update({f"J_data_{kk:.2f}": round(jd, 4), f"J_pred_if_bend_{kk:.2f}": round(jp, 4),
                    f"J_pred_other_{kk:.2f}": round(jo, 4), f"J_noise_{kk:.2f}": round(ne, 4),
                    f"nLeft_{kk:.2f}": int(((f < kk) & (f >= kk - args.hw)).sum()),
                    f"nRight_{kk:.2f}": int(((f >= kk) & (f <= kk + args.hw)).sum()),
                    f"maxJ_at_{kk:.2f}": loc, f"control_ok_{kk:.2f}": ctrl, f"verdict_{hyp}_{kk:.2f}": v})
    # ---- T2 slope profile
    slopes = {}
    for side, name, (lo, hi) in (("left", "L", args.fit_left), ("right", "R", args.fit_right)):
        f, t = tracks[name][0], tracks[name][1]
        m = (f >= lo - 0.15) & (f <= hi + 0.15)
        c, s = local_slope(f[m], t[m])
        if c.size:
            mm = (c >= lo) & (c <= hi)
            c, s = c[mm], s[mm]
        slopes[side] = (c, s)
        sb, mb, m0, m1 = slope_fit(c, s, S["lat"], S["lon"])
        row.update({f"s_best_{side}": sb, f"rms_best_{side}_ms_per_km": round(mb * 1e3, 1),
                    f"rms_s0_{side}_ms_per_km": round(m0 * 1e3, 1),
                    f"rms_s{args.s_alt:.2f}_{side}_ms_per_km": round(m1 * 1e3, 1)})
    # ---- T3 directivity (weak)
    env = np.abs(hilbert(S["x"], axis=1))
    amp = np.full(S["fib"].size, np.nan)
    for i in np.flatnonzero(S["good"] & np.isfinite(g)):
        mt = (S["t"] >= g[i] - 0.15) & (S["t"] <= g[i] + 0.15)
        amp[i] = env[i, mt].max()
    la = np.log10(amp / np.nanmedian(amp))
    las = np.full(la.size, np.nan)
    for i in range(la.size):
        w_ = la[max(0, i - 5):i + 6]
        if np.isfinite(w_).any():
            las[i] = np.nanmedian(w_)
    mfit = (S["fib"] >= 13.0) & (S["fib"] <= 21.0) & np.isfinite(las)
    for sv in (0.0, args.s_alt):
        d = np.log10(directivity(S["fib"], sv, S["lat"], S["lon"]) + 1e-6)
        d = d - np.nanmedian(d)
        row[f"dir_corr_s{sv:.2f}"] = round(float(np.corrcoef(las[mfit], np.clip(d[mfit], -2, None))[0, 1]), 3)
    rows.append(row)
    keep.append((S, g, tracks, slopes, row))
    print(f"{S['line']}/{S['shot']}: L seed {info['L'][0]:.3f} km -> {info['L'][2]}; "
          f"R seed {info['R'][0]:.3f} km -> {info['R'][2]}")

# ------------------------------------------------------------- report
print(f"\nexcerpt {os.path.basename(args.excerpt)}; tracking {args.band} Hz; vw {VW} km/s")
print("\nT1 hinge (pre-registered rule).  J in s/km.")
print(f"{'shot':>6} | {'J 16.40':>8} {'pred(a)':>8} {'noise':>6} {'nL/nR':>7} {'(a) verdict':>13} | "
      f"{'J 18.10':>8} {'pred(b)':>8} {'noise':>6} {'nL/nR':>7} {'(b) verdict':>13}")
for r in rows:
    print(f"{r['shot']:>6} | {r[f'J_data_{KA:.2f}']:>+8.3f} {r[f'J_pred_if_bend_{KA:.2f}']:>+8.3f} "
          f"{r[f'J_noise_{KA:.2f}']:>6.3f} {r[f'nLeft_{KA:.2f}']:>3d}/{r[f'nRight_{KA:.2f}']:<3d} "
          f"{r[f'verdict_a_{KA:.2f}']:>13} | {r[f'J_data_{KB:.2f}']:>+8.3f} {r[f'J_pred_if_bend_{KB:.2f}']:>+8.3f} "
          f"{r[f'J_noise_{KB:.2f}']:>6.3f} {r[f'nLeft_{KB:.2f}']:>3d}/{r[f'nRight_{KB:.2f}']:<3d} {r[f'verdict_b_{KB:.2f}']:>13}")
for hyp, kk in (("a", KA), ("b", KB)):
    v = [r[f"verdict_{hyp}_{kk:.2f}"] for r in rows]
    print(f"  ({hyp}) bend at {kk:.2f}: SUPPORTS {v.count('SUPPORTS')}, REJECTS {v.count('REJECTS')}, "
          f"inconclusive {v.count('inconclusive')}, not counted {v.count('not counted')} of {len(v)}")
print("\nT2 slope profile: best constant shift s (km) and rms slope misfit (ms/km)")
print(f"{'shot':>6} | {'s left':>7} {'rms':>6} {'rms s=0':>8} {'rms s=1.7':>9} | "
      f"{'s right':>7} {'rms':>6} {'rms s=0':>8} {'rms s=1.7':>9}")
for r in rows:
    print(f"{r['shot']:>6} | {r['s_best_left']:>+7.2f} {r['rms_best_left_ms_per_km']:>6.1f} "
          f"{r['rms_s0_left_ms_per_km']:>8.1f} {r[f'rms_s{args.s_alt:.2f}_left_ms_per_km']:>9.1f} | "
          f"{r['s_best_right']:>+7.2f} {r['rms_best_right_ms_per_km']:>6.1f} "
          f"{r['rms_s0_right_ms_per_km']:>8.1f} {r[f'rms_s{args.s_alt:.2f}_right_ms_per_km']:>9.1f}")
sl = np.array([r["s_best_left"] for r in rows], float)
sr = np.array([r["s_best_right"] for r in rows], float)
print(f"  left : median {np.nanmedian(sl):.2f} km, range {np.nanmin(sl):.2f}-{np.nanmax(sl):.2f}")
print(f"  right: median {np.nanmedian(sr):.2f} km, range {np.nanmin(sr):.2f}-{np.nanmax(sr):.2f}")
print("\nT3 directivity (weak evidence): corr(observed log amplitude, predicted), 13-21 km")
for r in rows:
    print(f"{r['shot']:>6} | s=0 {r['dir_corr_s0.00']:+.2f}   s={args.s_alt:.2f} {r[f'dir_corr_s{args.s_alt:.2f}']:+.2f}")

# ------------------------------------------------------------- files
tag = f"{len(rows)}shots{('_' + args.tag) if args.tag else ''}_{stamp}"
fp = P.out(f"kink_picks_v9_{tag}.csv")
with open(fp, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["line", "shot", "track", "fibre_km", "pick_s", "cc", "kept"])
    for S, g, tracks, _, _ in keep:
        for name in ("L", "R"):
            _, _, idx, p, c = tracks[name]
            for i, pp, cc in zip(idx, p, c):
                w.writerow([S["line"], S["shot"], name, f"{S['fib'][i]:.3f}", f"{pp:.4f}", f"{cc:.3f}",
                            int(cc >= args.ccmin)])
fs_ = P.out(f"kink_summary_v9_{tag}.csv")
with open(fs_, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

n = len(keep)
nc, nr = 4, int(np.ceil(n / 4))
fig, axes = plt.subplots(nr, nc, figsize=(6 * nc, 4.4 * nr), squeeze=False)
for k, (S, g, tracks, _, _) in enumerate(keep):
    ax = axes[k // nc, k % nc]
    m = (S["fib"] >= 12.0) & (S["fib"] <= 22.0) & S["good"]
    tm = (S["t"] >= 0.3) & (S["t"] <= 3.5)
    xs = S["x"][m][:, tm]
    xs = xs / (np.abs(xs).max(axis=1, keepdims=True) + 1e-20)
    ax.pcolormesh(S["fib"][m], S["t"][tm], xs.T, cmap="gray", vmin=-1, vmax=1, shading="nearest", rasterized=True)
    ax.plot(tracks["L"][0], tracks["L"][1], ".", color="yellow", ms=1.2, label="L track")
    ax.plot(tracks["R"][0], tracks["R"][1], ".", color="cyan", ms=1.2, label="R track")
    for xv, cl in ((KA, "tab:red"), (KB, "tab:blue")):
        ax.axvline(xv, color=cl, ls="--", lw=0.8)
    ax.set_xlim(12, 22)
    ax.set_ylim(3.5, 0.3)
    ax.set_title(f"{S['line']}/{S['shot']} 3-15 Hz, per-trace norm", fontsize=9)
    ax.set_xlabel("observed fibre km")
    ax.set_ylabel("s after header integer second")
    if k == 0:
        ax.legend(fontsize=7, loc="lower left")
for k in range(n, nr * nc):
    axes[k // nc, k % nc].axis("off")
fig.tight_layout()
pg = P.fig(f"kink_gather_v9_{tag}.png")
fig.savefig(pg, dpi=90)
plt.close(fig)

fig, axes = plt.subplots(nr, nc, figsize=(6 * nc, 4.0 * nr), squeeze=False)
for k, (S, g, tracks, slopes, row) in enumerate(keep):
    ax = axes[k // nc, k % nc]
    for side, col in (("left", "k"), ("right", "0.45")):
        if slopes[side][0].size:
            ax.plot(*slopes[side], ".", color=col, ms=2)
    ff = np.arange(13.5, 20.5, 0.01)
    for sv, cl in ((0.0, "tab:blue"), (1.0, "tab:green"), (args.s_alt, "tab:red")):
        tp = travel(ff, sv, S["lat"], S["lon"])
        ax.plot(ff[1:], np.diff(tp) / 0.01, color=cl, lw=0.8, label=f"geometry s = {sv:.2f}")
    for xv in (KA, KB):
        ax.axvline(xv, color="0.5", ls=":", lw=0.8)
    ax.set_ylim(-0.75, 0.75)
    ax.set_xlim(13.5, 20.5)
    ax.set_title(f"{S['shot']}: best s left {row['s_best_left']:.2f}, right {row['s_best_right']:.2f} km", fontsize=9)
    ax.set_xlabel("observed fibre km")
    ax.set_ylabel("dt/df (s/km)")
    if k == 0:
        ax.legend(fontsize=7, loc="upper left")
for k in range(n, nr * nc):
    axes[k // nc, k % nc].axis("off")
fig.tight_layout()
psl = P.fig(f"kink_slope_v9_{tag}.png")
fig.savefig(psl, dpi=90)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(19, 5))
sh = [r["shot"] for r in rows]
for ax, (hyp, kk) in zip(axes[:2], (("a", KA), ("b", KB))):
    jd = [r[f"J_data_{kk:.2f}"] for r in rows]
    jp = [r[f"J_pred_if_bend_{kk:.2f}"] for r in rows]
    ne = [2 * r[f"J_noise_{kk:.2f}"] for r in rows]
    ax.errorbar(sh, jd, yerr=ne, fmt="ko", ms=4, capsize=2, label="data J +/- 2 x empirical noise")
    ax.plot(sh, jp, "s", mfc="none", ms=7, color="tab:red" if hyp == "a" else "tab:blue",
            label="predicted if the bend were here")
    ax.axhline(0, color="0.3", lw=0.5)
    ax.set_xlabel("MR01 shot")
    ax.set_ylabel("slope jump J (s/km)")
    ax.set_title(f"T1 ({hyp}): sharp bend at observed fibre {kk:.2f} km?")
    ax.legend(fontsize=8)
ax = axes[2]
ax.plot(sh, sl, "ko", label=f"left ({args.fit_left[0]}-{args.fit_left[1]} km)")
ax.plot(sh, sr, "s", mfc="none", color="k", label=f"right ({args.fit_right[0]}-{args.fit_right[1]} km)")
ax.axhline(0, color="tab:blue", lw=1, label="(b): s = 0")
ax.axhline(args.s_alt, color="tab:red", lw=1, label=f"(a): s = {args.s_alt:.2f}")
ax.set_ylim(-0.6, 2.6)
ax.set_xlabel("MR01 shot")
ax.set_ylabel("best constant shift s (km)")
ax.set_title("T2: shift from the slope profile (clock-independent)")
ax.legend(fontsize=8)
fig.tight_layout()
pdc = P.fig(f"kink_decision_v9_{tag}.png")
fig.savefig(pdc, dpi=110)
plt.close(fig)
print(f"\nwrote {fp}\nwrote {fs_}\nwrote {pg}\nwrote {psl}\nwrote {pdc}")
