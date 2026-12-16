#!/usr/bin/env python3
"""s1c_kink_test_v8.py -- Study 2, Step 1c: WHERE on the fibre axis is the bend?

rev4 s6.3 kink-position test, MR01 shots, clock-independent.
  (a) fibre-distance shift s = 1.70 km -> the 18.10 km table bend shows at fibre 16.40
  (b) fibre distance right, route wrong -> the bend shows at fibre 18.10
A constant clock (and the per-shot constant c) moves the curve, never the kink.

2026-12-16 result that motivates v6 (kink_hinge_scan_v1, on the v3/v5 picks):
  MR01 1698-1700 show NO slope jump at fibre 18.10 (|J| < 0.05 s/km, s = 0
  geometry predicts about -0.3 s/km; the control recovers it).  Fibre 16.40
  could not be tested: no shot had picks on both sides of 16.40.
  MR02 is not diagnostic: the control fails (bend coincides with the apex).

Method
  1. Pick the direct water wave by cross-correlation tracking (v5 tracker),
     both wings from a checked seed.
  2. Hinge scan: at each candidate fb, fit t = cubic(f - fb) + J * max(f - fb, 0)
     over fb +/- --hw km.  J = slope jump, s/km.
  3. Can-fail control: the same scan on synthetic times from the table geometry
     with s = 0 (kink at 18.10) and s = 1.70 (kink at 16.40), sampled at the
     SAME pick positions, plus noise at the data's residual level.
  4. Empirical noise of J: std of the data J over 15.5-19.8 km, excluding
     +/- (hw + 0.1) km around 16.40 and 18.10 (a real kink has side lobes at +/- hw).  Formal sigmas are too small (picks
     are correlated by the tracker); decisions use this empirical value.

Changes from v7 (v7 kept; its 2026-12-16 16:17 run on MR01/1699 is VOID)
  v7 seeded 1699 at 20.945 km with onset +2.644 s, 0.16 s BEFORE the direct water
  wave (v3 2.805 s; table s = 1.70 with the fitted c gives 2.816 s).  At that
  channel the horizontal offset is about 6 km, beyond the water / refraction
  crossover (< 4 km, rev4): the first energy is a sediment refraction, not the
  water wave.  Against v5: median -121 ms, MAD 11 ms on 320 channels -> not the
  same phase.  The right wing stopped at 21.09 km on the slope gate (0.772 s/km),
  i.e. at a phase switch.
  Fix -- APEX SEED (default --seed-mode apex):
  - per channel in --apex-range, first-arrival onset (v7 method) on channels with
    SNR >= --apex-snr-min; onset median-smoothed along the fibre (--apex-smooth);
  - seed = the earliest smoothed onset = the water-wave apex, where the direct
    water wave IS the first arrival (offset ~2.5 km for MR01);
  - checks: apex not within 0.3 km of the range edge; smoothed onset falls on both
    sides (V shape); the seed channel's own onset within 20 ms of the smoothed
    curve.  From the apex the cc tracker follows the water-wave waveform outward,
    as v3/v5 did, past the crossover.
  - --seed-mode snr keeps the v7 behaviour.
  - --ref-picks verdict: the MEDIAN difference is an onset-definition offset (v5 uses
    0.3 x max, v8 uses k x noise; on synthetics -63 and -101 ms for the correct
    phase), so it is reported but not tested.  Same phase = p5-p95 spread < 60 ms
    and |trend along the fibre| < 10 ms/km (synthetics: correct phase 29-37 ms and
    -2 ms/km; a wrong-phase seed 569 ms and -34 ms/km).  A water/refraction switch shows as a
    trend of order 100 ms/km (slowness difference ~0.1 s/km).
  - --minfrac default 0.5 -> 0.35: bad-channel gaps at 16.1-16.5 km (known from the
    v3/v5 pick lists before this run) leave too few kept picks at 16.40.  The
    control is scanned at the same positions, so the comparison stays fair.
    Kept-pick counts on each side of 16.40 and 18.10 are printed.

Changes from v6 (v6 kept; its 2026-12-16 14:54 run on MR01/1699 is VOID)
  v6 seeded 1699 at 20.945 km with onset +3.392 s.  v3/v5 picked the direct water
  wave there at 2.805 / 2.850 s.  v6 walked back from the envelope MAXIMUM, which
  belonged to a stronger later phase about 0.55 s after the direct wave, and then
  tracked that phase: its slope reached 0.87 s/km at 17.5-18 km, steeper than
  1/vw = 0.676 s/km, which no direct water wave can do.  Two bugs, both fixed:
  - ONSET = FIRST ARRIVAL: noise level from --noise-win (before any water wave can
    arrive); onset = first sample where the envelope exceeds --k-noise x noise and
    stays above it for --onset-hold s.  Not the maximum.
  - PHYSICAL SLOPE GATE: the direct water wave obeys |dt/df| <= 1/vw.  The per-step
    lag tolerance is cut from 4 ms to one sample, and the track stops when the
    apparent slowness over the last --slope-len km exceeds --slope-max x 1/vw.
  Also:
  - weak-zone crossing: --stop-after 40, --cc-track 0.3 (weak picks are still
    NOT kept and NOT used in the scan);
  - --ref-picks: compare kept picks with an earlier pick CSV (v3/v5) on the same
    shot and channels -- a regression check that the same phase is tracked;
  - gather QC window starts 1.0 s before the earliest pick; a cc-vs-fibre panel
    is added to the hinge figure.

Changes from v5 (v5 kept)
  - SEED CHECK: onset searched backwards from the envelope maximum; a seed whose
    onset is within --edge s of the search window, or outside [tmin, tmax], is
    rejected and the next-best SNR channel is tried (v5 accepted the window edge
    -0.800 s on MR02 1691-1694 and lost those shots).
  - Tracking continues through weak traces: a pick with cc < --ccmin is recorded
    but not kept and not stacked; the track stops only after --stop-after
    consecutive picks with cc < --cc-track.  Stop reason printed per wing.
  - Time axis cropped to [t0, --tmax] and fibre to --win-km before filtering
    (memory).
  - No whole-cable position-model fits (A/B/C/lin/vw): this script answers only
    the kink-position question.  Those fits come after it.

Inputs : common/cache/csg_<LINE>_<SHOT>_<cache-tag>.npz   (clean_gather_v8.py)
         common/geometry/muroto_das_channel_geometry.csv
Outputs: study2_tomo/out/kink_picks_v8_<tag>.csv     every channel, every shot
         study2_tomo/out/kink_summary_v8_<tag>.csv   one row per shot
         study2_tomo/out/kink_hinge_v8_<tag>.csv     J(fb) scans, data and controls
         study2_tomo/fig/kink_hinge_v8_<tag>.png     slope + hinge scan per shot
         study2_tomo/fig/kink_gather_v8_<tag>.png    gather 14-21 km with picks
"""
import os
import sys
import csv
import argparse
import datetime as dt

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
from muroto_paths import P, VW_KMS  # noqa: E402

P.use("study2")
WGS84_A, WGS84_E2 = 6378.137, 0.00669437999014

ap = argparse.ArgumentParser(description="Kink-position test (v8).")
ap.add_argument("--shots", nargs="+", required=True, help="LINE:SHOT ...")
ap.add_argument("--cache-tag", default="p30full")
ap.add_argument("--win-km", type=float, nargs=2, default=[12.0, 28.0])
ap.add_argument("--band", type=float, nargs=2, default=[3.0, 15.0])
ap.add_argument("--twin", type=float, nargs=2, default=[-0.8, 6.0], help="seed search window, s")
ap.add_argument("--edge", type=float, default=0.05, help="reject a seed onset this close to the window, s")
ap.add_argument("--noise-win", type=float, nargs=2, default=[-0.8, -0.1],
                help="s; no direct water wave can arrive here (>= 0.9 km water, clock no worse than -0.7 s)")
ap.add_argument("--k-noise", type=float, default=6.0, help="onset threshold, x noise envelope median")
ap.add_argument("--onset-hold", type=float, default=0.02, help="s the envelope must stay above threshold")
ap.add_argument("--slope-max", type=float, default=1.10, help="stop if |dt/df| > this x 1/vw")
ap.add_argument("--slope-len", type=float, default=0.1, help="km over which the slope gate is evaluated")
ap.add_argument("--ref-picks", default="", help="earlier pick CSV (line,shot,fibre_km,pick_s,kept) to compare with")
ap.add_argument("--seed-range", type=float, nargs=2, default=[17.0, 21.0], help="fibre km")
ap.add_argument("--seed-tries", type=int, default=20)
ap.add_argument("--seed-mode", choices=["apex", "snr"], default="apex",
                help="apex: earliest first arrival (water-wave apex); snr: v7 behaviour")
ap.add_argument("--apex-range", type=float, nargs=2, default=[13.0, 21.0], help="fibre km searched for the apex")
ap.add_argument("--apex-snr-min", type=float, default=8.0)
ap.add_argument("--apex-smooth", type=int, default=21, help="channels, median filter on the onset curve")
ap.add_argument("--seg", type=float, nargs=2, default=[0.05, 0.25])
ap.add_argument("--ccmin", type=float, default=0.6, help="pick kept (used in the scan) if cc >= this")
ap.add_argument("--cc-track", type=float, default=0.3, help="a pick below this counts toward stopping")
ap.add_argument("--nstack", type=int, default=5)
ap.add_argument("--stop-after", type=int, default=40)
ap.add_argument("--max-gap", type=float, default=0.3, help="km")
ap.add_argument("--gap-search", type=float, default=0.012, help="s")
ap.add_argument("--tmin", type=float, default=-0.5)
ap.add_argument("--tmax", type=float, default=12.0)
ap.add_argument("--hw", type=float, default=0.5, help="hinge half window, km")
ap.add_argument("--minfrac", type=float, default=0.35, help="min kept-pick fraction on each side of fb")
ap.add_argument("--kinks", type=float, nargs=2, default=[16.40, 18.10], help="(a) and (b) positions, km")
ap.add_argument("--s-alt", type=float, default=1.70, help="shift giving the (a) kink, km")
ap.add_argument("--quiet", type=float, nargs=2, default=[15.5, 19.8], help="km range for the empirical J noise")
ap.add_argument("--tag", default="")
args = ap.parse_args()
VW0 = float(VW_KMS)
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
DF = 0.01
rng = np.random.default_rng(6)

# ---------------------------------------------------------------- geometry
g = np.genfromtxt(P.require(P.geometry("muroto_das_channel_geometry.csv")),
                  delimiter=",", names=True, dtype=None, encoding="utf-8")
o = np.argsort(g["fibre_km"].astype(float))
GF = g["fibre_km"].astype(float)[o]
GLA = g["lat"].astype(float)[o]
GLO = g["lon"].astype(float)[o]
GZ = np.abs(g["depth_m"].astype(float)[o]) / 1000.0


def enu(lat, lon, lat0, lon0):
    phm = np.radians((np.asarray(lat) + lat0) / 2.0)
    w = 1.0 - WGS84_E2 * np.sin(phm) ** 2
    M = WGS84_A * (1.0 - WGS84_E2) / w ** 1.5
    N = WGS84_A / np.sqrt(w)
    return (np.radians(np.asarray(lon) - lon0) * N * np.cos(phm),
            np.radians(np.asarray(lat) - lat0) * M)


def travel(fib, s, lat, lon):
    """R/vw for channels at observed fibre km `fib`, table row fib + s (v5 convention)."""
    f = fib + s
    la, lo, zz = np.interp(f, GF, GLA), np.interp(f, GF, GLO), np.interp(f, GF, GZ)
    e, nn = enu(la, lo, lat, lon)
    return np.sqrt(e ** 2 + nn ** 2 + zz ** 2) / VW0


# ---------------------------------------------------------------- picking
def _seg(x, i, tc, t0, fs, n1, n2):
    k = int(round((tc - t0) * fs))
    if k - n1 < 0 or k + n2 > x.shape[1]:
        return None
    s = x[i, k - n1:k + n2].astype(np.float64)
    s = s - s.mean()
    nrm = np.sqrt(s @ s)
    return s / nrm if nrm > 0 else None


def _track(x, fib, seed, p_seed, t0, fs, step):
    n1, n2 = int(round(args.seg[0] * fs)), int(round(args.seg[1] * fs))
    out = {}
    stack = [_seg(x, seed, p_seed, t0, fs, n1, n2)]
    kept_f, kept_p = [fib[seed]], [p_seed]
    prev_i, prev_p, low = seed, p_seed, 0
    hist_f, hist_p = [fib[seed]], [p_seed]
    i = seed + step
    reason = "end of window"
    while 0 <= i < x.shape[0]:
        gap = abs(fib[i] - fib[prev_i])
        if gap > args.max_gap:
            reason = f"gap {gap:.2f} km at {fib[prev_i]:.2f}"
            break
        ref = np.mean(stack[-args.nstack:], axis=0)
        ref /= np.sqrt(ref @ ref)
        if gap <= 0.015:
            centre, half = prev_p, gap / VW0 * 1.05 + 1.0 / fs
        else:
            if len(kept_f) >= 10:
                sl = np.polyfit(kept_f[-20:], kept_p[-20:], 1)[0]
                sl = float(np.clip(sl, -1.0 / VW0, 1.0 / VW0))
            else:
                sl = 0.0
            centre, half = prev_p + sl * (fib[i] - fib[prev_i]), args.gap_search
        lags = np.arange(-int(np.ceil(half * fs)), int(np.ceil(half * fs)) + 1)
        cc = np.full(lags.size, -2.0)
        for j, L in enumerate(lags):
            s = _seg(x, i, centre + L / fs, t0, fs, n1, n2)
            if s is not None:
                cc[j] = s @ ref
        j = int(np.argmax(cc))
        if cc[j] <= -1.5:
            reason = f"time window edge at {fib[i]:.2f}"
            break
        dl = 0.0
        if 0 < j < lags.size - 1:
            a, b, c = cc[j - 1], cc[j], cc[j + 1]
            den = a - 2 * b + c
            if den < 0:
                dl = 0.5 * (a - c) / den
        p = centre + (lags[j] + dl) / fs
        if not (args.tmin <= p <= args.tmax):
            reason = f"pick {p:+.2f} s outside [tmin, tmax] at {fib[i]:.2f}"
            break
        out[i] = (p, float(cc[j]))
        if cc[j] >= args.ccmin:
            hist_f.append(fib[i])
            hist_p.append(p)
        # physical slope gate on the KEPT picks of the last --slope-len km
        hf, hp = np.asarray(hist_f), np.asarray(hist_p)
        near = np.abs(hf - fib[i]) <= args.slope_len
        if cc[j] >= args.ccmin and near.sum() >= 5 and np.ptp(hf[near]) >= 0.8 * args.slope_len:
            slo = abs(np.polyfit(hf[near], hp[near], 1)[0])
            if slo > args.slope_max / VW0:
                del out[i]
                reason = (f"apparent slowness {slo:.3f} s/km > {args.slope_max:.2f}/vw "
                          f"at {fib[i]:.2f} (not a direct water wave)")
                break
        if cc[j] >= args.ccmin:
            s = _seg(x, i, p, t0, fs, n1, n2)
            if s is not None:
                stack.append(s)
            kept_f.append(fib[i])
            kept_p.append(p)
        if cc[j] < args.cc_track:
            low += 1
            if low >= args.stop_after:
                reason = f"{low} weak picks (cc < {args.cc_track}) ending at {fib[i]:.2f}"
                break
        else:
            low = 0
        prev_i, prev_p = i, p
        i += step
    return out, reason


def _onset(e, tt, fs):
    """First arrival: first sample after the noise window where the envelope exceeds
    k_noise x (noise median) and stays above it for onset_hold s.  None if not found."""
    nw = (tt >= args.noise_win[0]) & (tt <= args.noise_win[1])
    if nw.sum() < 20:
        return None
    thr = args.k_noise * np.median(e[nw])
    hold = max(int(round(args.onset_hold * fs)), 1)
    above = (e > thr) & (tt > args.noise_win[1])
    run = np.convolve(above.astype(int), np.ones(hold, int), "valid") == hold
    idx = np.flatnonzero(run)
    return float(tt[idx[0]]) if idx.size else None


def pick_shot(spec):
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
    nt = min(z["data"].shape[1], int(round((args.tmax + 0.5 - t0) * fs)))
    m = (fib >= args.win_km[0]) & (fib <= args.win_km[1]) & ~bad
    d = z["data"][srt][m, :nt]
    t = t0 + np.arange(nt) / fs
    sos = butter(4, [args.band[0] / (fs / 2), args.band[1] / (fs / 2)], btype="bandpass", output="sos")
    x = sosfiltfilt(sos, d.astype(np.float64), axis=1)
    del d
    fibm = fib[m]
    tw = (t >= args.twin[0]) & (t <= args.twin[1])
    env = np.abs(hilbert(x[:, tw], axis=1))
    snr = env.max(axis=1) / np.median(env, axis=1)
    sr = np.flatnonzero((fibm >= args.seed_range[0]) & (fibm <= args.seed_range[1]))
    if sr.size == 0:
        raise SystemExit(f"{spec}: no usable channel in seed range {args.seed_range}")
    seed = p_seed = None
    tries = 0
    if args.seed_mode == "apex":
        ar = np.flatnonzero((fibm >= args.apex_range[0]) & (fibm <= args.apex_range[1])
                            & (snr >= args.apex_snr_min))
        ons = np.array([_onset(env[c], t[tw], fs) for c in ar], dtype=object)
        okc = np.array([o is not None for o in ons])
        ar, ons = ar[okc], ons[okc].astype(float)
        if ar.size < 3 * args.apex_smooth:
            print(f"{spec}: only {ar.size} channels with an onset in {args.apex_range} -- shot skipped")
            return None
        hw_ = args.apex_smooth // 2
        sm = np.array([np.median(ons[max(0, i - hw_):i + hw_ + 1]) for i in range(ons.size)])
        ia = int(np.argmin(sm))
        fa = fibm[ar[ia]]
        lo_ok = fa - args.apex_range[0] > 0.3
        hi_ok = args.apex_range[1] - fa > 0.3
        lm = (fibm[ar] >= fa - 0.5) & (fibm[ar] < fa)
        rmk = (fibm[ar] > fa) & (fibm[ar] <= fa + 0.5)
        sl_l = np.polyfit(fibm[ar][lm], sm[lm], 1)[0] if lm.sum() > 5 else np.nan
        sl_r = np.polyfit(fibm[ar][rmk], sm[rmk], 1)[0] if rmk.sum() > 5 else np.nan
        print(f"{spec}: apex search {args.apex_range} km, {ar.size} channels with onset; "
              f"earliest smoothed onset {sm[ia]:+.3f} s at {fa:.3f} km; "
              f"slope left {sl_l:+.3f} / right {sl_r:+.3f} s/km")
        if not (lo_ok and hi_ok):
            print(f"{spec}: apex within 0.3 km of the search edge -- widen --apex-range; shot skipped")
            return None
        if not (sl_l <= 0.05 and sl_r >= -0.05):
            print(f"{spec}: onset curve is not V-shaped around the apex -- shot skipped")
            return None
        near = np.flatnonzero(np.abs(fibm[ar] - fa) <= 0.1)
        near = near[np.abs(ons[near] - sm[ia]) <= 0.02]
        if near.size == 0:
            print(f"{spec}: no channel near the apex with its own onset within 20 ms -- shot skipped")
            return None
        best = near[np.argmax(snr[ar][near])]
        seed, p_seed, tries = int(ar[best]), float(ons[best]), 1
    for cand in ([] if seed is not None else sr[np.argsort(snr[sr])[::-1]][:args.seed_tries]):
        tries += 1
        on = _onset(env[cand], t[tw], fs)
        if on is None:
            continue
        if on < args.twin[0] + args.edge or on > args.twin[1] - args.edge:
            continue
        if not (args.tmin <= on <= args.tmax):
            continue
        seed, p_seed = int(cand), on
        break
    if seed is None:
        print(f"{spec}: NO VALID SEED in {args.seed_tries} tries -- shot skipped")
        return None
    pk = np.full(fibm.size, np.nan)
    cc = np.full(fibm.size, np.nan)
    pk[seed], cc[seed] = p_seed, 1.0
    wings = {}
    for step, name in ((-1, "left"), (+1, "right")):
        out, reason = _track(x, fibm, seed, p_seed, t0, fs, step)
        for i, (p, c) in out.items():
            pk[i], cc[i] = p, c
        wings[name] = reason
    ok = np.isfinite(pk) & (cc >= args.ccmin)
    lo, hi = fibm[ok & (fibm <= fibm[seed])], fibm[ok & (fibm >= fibm[seed])]
    print(f"{spec}: seed {fibm[seed]:.3f} km, SNR {snr[seed]:.0f}, onset {p_seed:+.3f} s (try {tries})")
    print(f"    left : {lo.min():.2f}-{fibm[seed]:.2f} km, {lo.size} kept; stop: {wings['left']}")
    print(f"    right: {fibm[seed]:.2f}-{hi.max():.2f} km, {hi.size} kept; stop: {wings['right']}")
    # gather snippet for the QC figure: 14-21 km, around the picks
    sel = (fibm >= 14.0) & (fibm <= 21.0)
    snip = None
    if sel.any() and np.isfinite(pk[sel]).any():
        ta = max(np.nanmin(pk[sel]) - 1.0, t[0])
        tb = np.nanmax(pk[sel]) + 0.8
        kk = (t >= ta) & (t <= tb)
        xs = x[sel][:, kk]
        xs = xs / (np.abs(xs).max(axis=1, keepdims=True) + 1e-20)
        snip = (fibm[sel], t[kk], xs.astype(np.float32))
    return dict(line=line, shot=int(shot), lat=float(z["shot_lat"]), lon=float(z["shot_lon"]),
                fib=fibm, pick=pk, cc=cc, ok=ok, seed_km=fibm[seed], seed_snr=float(snr[seed]),
                seed_t=p_seed, tries=tries, left=wings["left"], right=wings["right"],
                left_span=(lo.min(), fibm[seed]), right_span=(fibm[seed], hi.max()), snip=snip)


# ---------------------------------------------------------------- hinge scan
def hinge_fit(f, t, fb):
    x = f - fb
    left, right = (x < 0) & (x >= -args.hw), (x >= 0) & (x <= args.hw)
    nmin = args.minfrac * args.hw / DF
    if left.sum() < nmin or right.sum() < nmin:
        return np.nan, np.nan, np.nan
    mm = left | right
    x, y = x[mm], t[mm]
    A = np.column_stack([np.ones_like(x), x, x ** 2, x ** 3, np.maximum(x, 0)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    s2 = r @ r / max(len(y) - A.shape[1], 1)
    cov = s2 * np.linalg.inv(A.T @ A)
    return coef[4], np.sqrt(cov[4, 4]), np.sqrt(s2)


def scan(f, t):
    grid = np.round(np.arange(np.floor(f.min() * 100) / 100, f.max() + 1e-9, DF), 3)
    out = np.array([hinge_fit(f, t, gg) for gg in grid])
    return grid, out[:, 0], out[:, 1], out[:, 2]


def val(grid, J, x):
    i = int(np.argmin(np.abs(grid - x)))
    return J[i] if abs(grid[i] - x) < 0.006 else np.nan


def best_near(grid, J, x, half=0.6):
    m = np.isfinite(J) & (np.abs(grid - x) <= half)
    if not m.any():
        return np.nan, np.nan
    i = np.flatnonzero(m)[np.argmax(np.abs(J[m]))]
    return grid[i], J[i]


# ---------------------------------------------------------------- run
shots = [s for s in (pick_shot(sp) for sp in args.shots) if s is not None]
if not shots:
    raise SystemExit("no shot picked")
KA, KB = args.kinks
REF = None
if args.ref_picks:
    REF = np.genfromtxt(P.require(args.ref_picks), delimiter=",", names=True, dtype=None, encoding="utf-8")
summary, scans = [], []
for sh in shots:
    f, t = sh["fib"][sh["ok"]], sh["pick"][sh["ok"]]
    ref_med = ref_mad = ref_spread = ref_trend = np.nan
    ref_n = 0
    if REF is not None:
        rm = (REF["line"] == sh["line"]) & (REF["shot"] == sh["shot"]) & (REF["kept"] == 1)
        if rm.any():
            rf = np.round(REF["fibre_km"][rm].astype(float), 3)
            rp = REF["pick_s"][rm].astype(float)
            lut = dict(zip(rf, rp))
            pairs = [(x, t[i] - lut[x]) for i, x in enumerate(np.round(f, 3)) if x in lut]
            ref_n = len(pairs)
            if ref_n:
                xf = np.array([q[0] for q in pairs])
                dd = np.array([q[1] for q in pairs])
                ref_med = float(np.median(dd))
                ref_mad = float(np.median(np.abs(dd - ref_med)))
                ref_spread = float(np.percentile(dd, 95) - np.percentile(dd, 5))
                ref_trend = float(np.polyfit(xf, dd, 1)[0]) if np.ptp(xf) > 0.5 else np.nan
        same = (np.isfinite(ref_spread) and ref_spread < 0.060 and np.isfinite(ref_trend)
                and abs(ref_trend) < 0.010)
        print(f"{sh['line']}/{sh['shot']}: vs --ref-picks on {ref_n} common channels: "
              f"median {ref_med*1e3:+.1f} ms (onset-definition offset, not a test), MAD {ref_mad*1e3:.1f} ms, "
              f"p5-p95 spread {ref_spread*1e3:.1f} ms, trend {ref_trend*1e3:+.1f} ms/km "
              f"-> {'SAME PHASE' if same else 'DIFFERENT PHASE OR PHASE SWITCH'} "
              f"(same phase: spread < 60 ms and |trend| < 10 ms/km)")
    grid, J, sJ, rs = scan(f, t)
    noise = float(np.nanmedian(rs)) if np.isfinite(rs).any() else 0.005
    q = np.isfinite(J) & (grid >= args.quiet[0]) & (grid <= args.quiet[1]) \
        & (np.abs(grid - KA) > args.hw + 0.1) & (np.abs(grid - KB) > args.hw + 0.1)
    s_emp = float(np.std(J[q])) if q.sum() > 20 else np.nan
    syn = {}
    for lab, s in (("s0", 0.0), ("salt", args.s_alt)):
        ts = travel(f, s, sh["lat"], sh["lon"]) + rng.normal(0, noise, f.size)
        syn[lab] = scan(f, ts)
    row = dict(line=sh["line"], shot=sh["shot"], seed_km=round(sh["seed_km"], 3),
               seed_snr=round(sh["seed_snr"], 1), seed_onset_s=round(sh["seed_t"], 3), seed_tries=sh["tries"],
               left_km=f"{sh['left_span'][0]:.2f}-{sh['left_span'][1]:.2f}",
               right_km=f"{sh['right_span'][0]:.2f}-{sh['right_span'][1]:.2f}",
               left_stop=sh["left"], right_stop=sh["right"], n_kept=int(sh["ok"].sum()),
               resid_ms=round(noise * 1e3, 2), J_noise_emp=round(s_emp, 4),
               ref_n=ref_n, ref_median_ms=round(ref_med * 1e3, 1), ref_mad_ms=round(ref_mad * 1e3, 1),
               ref_spread_ms=round(ref_spread * 1e3, 1), ref_trend_ms_per_km=round(ref_trend * 1e3, 1))
    for lab, k, synlab in (("a", KA, "salt"), ("b", KB, "s0")):
        jd = val(grid, J, k)
        js = val(*syn[synlab][:2], k)
        loc, jbest = best_near(*syn[synlab][:2], k)
        ctrl = bool(np.isfinite(js) and np.isfinite(s_emp) and abs(js) > 4 * s_emp and abs(loc - k) <= 0.1)
        dloc, djbest = best_near(grid, J, k)
        row[f"n_left_{k:.2f}"] = int(((f < k) & (f >= k - args.hw)).sum())
        row[f"n_right_{k:.2f}"] = int(((f >= k) & (f <= k + args.hw)).sum())
        row.update({f"J_data_{k:.2f}": round(jd, 4), f"Jsig_formal_{k:.2f}": round(val(grid, sJ, k), 4),
                    f"J_pred_{k:.2f}": round(js, 4), f"control_ok_{k:.2f}": ctrl,
                    f"data_max_J_near_{k:.2f}_at": dloc, f"data_max_J_near_{k:.2f}": round(djbest, 4),
                    f"z_emp_{k:.2f}": round(jd / s_emp, 2) if np.isfinite(s_emp) and s_emp > 0 else np.nan})
    summary.append(row)
    scans.append((sh, grid, J, sJ, syn, s_emp))
    print(f"\n{sh['line']}/{sh['shot']}: residual {noise*1e3:.1f} ms, empirical J noise {s_emp:.3f} s/km")
    for k, synlab, hyp in ((KA, "salt", "(a)"), (KB, "s0", "(b)")):
        print(f"    {hyp} fibre {k:.2f}: data J {row[f'J_data_{k:.2f}']:+.3f}   predicted {row[f'J_pred_{k:.2f}']:+.3f}"
              f"   control {'OK' if row[f'control_ok_{k:.2f}'] else 'FAILS / not testable'}"
              f"   kept picks L/R {row[f'n_left_{k:.2f}']}/{row[f'n_right_{k:.2f}']} (need >= {int(args.minfrac*args.hw/DF)})"
              f"   largest data |J| within 0.6 km: {row[f'data_max_J_near_{k:.2f}']:+.3f} at {row[f'data_max_J_near_{k:.2f}_at']}")

# ---------------------------------------------------------------- outputs
n = len(shots)
tag = f"{n}shots_{args.win_km[0]:.0f}-{args.win_km[1]:.0f}km{('_' + args.tag) if args.tag else ''}_{stamp}"
pick_csv = P.out(f"kink_picks_v8_{tag}.csv")
sum_csv = P.out(f"kink_summary_v8_{tag}.csv")
hin_csv = P.out(f"kink_hinge_v8_{tag}.csv")
with open(pick_csv, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["line", "shot", "fibre_km", "pick_s", "cc", "kept", "R_over_vw_s0.00", f"R_over_vw_s{args.s_alt:.2f}"])
    for sh in shots:
        r0 = travel(sh["fib"], 0.0, sh["lat"], sh["lon"])
        r1 = travel(sh["fib"], args.s_alt, sh["lat"], sh["lon"])
        for i in range(sh["fib"].size):
            w.writerow([sh["line"], sh["shot"], f"{sh['fib'][i]:.3f}", f"{sh['pick'][i]:.4f}",
                        f"{sh['cc'][i]:.3f}", int(sh["ok"][i]), f"{r0[i]:.4f}", f"{r1[i]:.4f}"])
with open(sum_csv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)
with open(hin_csv, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["line", "shot", "fb_km", "J_data", "Jsig_formal", "J_syn_s0.00", f"J_syn_s{args.s_alt:.2f}"])
    for sh, grid, J, sJ, syn, _ in scans:
        j0 = np.interp(grid, syn["s0"][0], syn["s0"][1], left=np.nan, right=np.nan)
        j1 = np.interp(grid, syn["salt"][0], syn["salt"][1], left=np.nan, right=np.nan)
        for i in range(grid.size):
            w.writerow([sh["line"], sh["shot"], f"{grid[i]:.3f}", f"{J[i]:.5f}", f"{sJ[i]:.5f}",
                        f"{j0[i]:.5f}", f"{j1[i]:.5f}"])

XL = (14.0, 21.5)
fig, axes = plt.subplots(n, 3, figsize=(20, 2.5 * n), squeeze=False)
for k, (sh, grid, J, sJ, syn, s_emp) in enumerate(scans):
    f, t = sh["fib"][sh["ok"]], sh["pick"][sh["ok"]]
    ax = axes[k, 0]
    cf, sl = [], []
    for c in np.arange(f.min() + 0.1, f.max() - 0.1, 0.02):
        mm = np.abs(f - c) <= 0.1
        if mm.sum() > 10:
            cf.append(c)
            sl.append(np.polyfit(f[mm], t[mm], 1)[0])
    ax.plot(cf, sl, "k-", lw=1, label="data")
    ff = np.arange(XL[0], XL[1], 0.01)
    for s, col in ((0.0, "tab:blue"), (args.s_alt, "tab:red")):
        tt = travel(ff, s, sh["lat"], sh["lon"])
        ax.plot(ff[1:], np.diff(tt) / 0.01, color=col, lw=0.8, label=f"table, s = {s:.2f}")
    for x_, col in ((KB, "tab:blue"), (KA, "tab:red")):
        ax.axvline(x_, color=col, ls="--", lw=0.8)
    ax.set_xlim(*XL)
    ax.set_ylabel("dt/df (s/km)")
    ax.set_title(f"{sh['line']}/{sh['shot']}: local slope (clock-independent)", fontsize=9)
    ax.legend(fontsize=6)
    ax = axes[k, 1]
    ax.plot(grid, J, "k-", lw=1, label="data J")
    if np.isfinite(s_emp):
        ax.axhspan(-2 * s_emp, 2 * s_emp, color="0.85", lw=0, label="+/- 2 x empirical J noise")
    ax.plot(syn["s0"][0], syn["s0"][1], color="tab:blue", lw=0.8, label="control s = 0 (kink 18.10)")
    ax.plot(syn["salt"][0], syn["salt"][1], color="tab:red", lw=0.8, label=f"control s = {args.s_alt:.2f} (kink {KA:.2f})")
    for x_, col in ((KB, "tab:blue"), (KA, "tab:red")):
        ax.axvline(x_, color=col, ls="--", lw=0.8)
    ax.axhline(0, color="0.3", lw=0.5)
    ax.set_xlim(*XL)
    ax.set_ylabel("slope jump J (s/km)")
    ax.set_title(f"hinge scan +/- {args.hw} km, cubic background", fontsize=9)
    ax.legend(fontsize=6)
    ax = axes[k, 2]
    pm = np.isfinite(sh["cc"])
    ax.plot(sh["fib"][pm], sh["cc"][pm], ".", ms=1.5, color="k")
    ax.axhline(args.ccmin, color="tab:green", lw=0.8, label=f"ccmin {args.ccmin} (kept)")
    ax.axhline(args.cc_track, color="tab:orange", lw=0.8, label=f"cc-track {args.cc_track}")
    for x_, col in ((KB, "tab:blue"), (KA, "tab:red")):
        ax.axvline(x_, color=col, ls="--", lw=0.8)
    ax.axvspan(14.2, 17.0, color="0.9", lw=0, label="low-sensitivity 14.2-17.0")
    ax.set_xlim(*XL)
    ax.set_ylim(-0.2, 1.05)
    ax.set_ylabel("cc")
    ax.set_title("tracking cc (all picks)", fontsize=9)
    ax.legend(fontsize=6)
for ax in axes[-1]:
    ax.set_xlabel("fibre km (observed axis)")
fig.tight_layout()
png1 = P.fig(f"kink_hinge_v8_{tag}.png")
fig.savefig(png1, dpi=110)
plt.close(fig)

ncol = 3
nrow = int(np.ceil(n / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(6 * ncol, 3.6 * nrow), squeeze=False)
for k, sh in enumerate(shots):
    ax = axes[k // ncol, k % ncol]
    if sh["snip"] is not None:
        fs_, ts_, xs_ = sh["snip"]
        ax.pcolormesh(fs_, ts_, xs_.T, cmap="gray", vmin=-1, vmax=1, shading="nearest", rasterized=True)
        mm = sh["ok"] & (sh["fib"] >= 14.0) & (sh["fib"] <= 21.0)
        ax.plot(sh["fib"][mm], sh["pick"][mm], ".", color="yellow", ms=1)
        wk = np.isfinite(sh["pick"]) & ~sh["ok"] & (sh["fib"] >= 14.0) & (sh["fib"] <= 21.0)
        ax.plot(sh["fib"][wk], sh["pick"][wk], ".", color="magenta", ms=1)
        ax.set_ylim(ts_[-1], ts_[0])
    for x_, col in ((KB, "tab:blue"), (KA, "tab:red")):
        ax.axvline(x_, color=col, ls="--", lw=0.8)
    ax.set_xlim(14.0, 21.0)
    ax.set_title(f"{sh['line']}/{sh['shot']}  yellow kept, magenta weak (cc < {args.ccmin})", fontsize=9)
    ax.set_xlabel("fibre km")
    ax.set_ylabel("t after shot-table time (s)")
for k in range(n, nrow * ncol):
    axes[k // ncol, k % ncol].axis("off")
fig.tight_layout()
png2 = P.fig(f"kink_gather_v8_{tag}.png")
fig.savefig(png2, dpi=110)
plt.close(fig)
print(f"\nwrote {pick_csv}\nwrote {sum_csv}\nwrote {hin_csv}\nwrote {png1}\nwrote {png2}")
