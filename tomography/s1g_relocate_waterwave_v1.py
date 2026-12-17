#!/usr/bin/env python3
"""s1g_relocate_waterwave_v1.py -- Study 2, Stage 1 (cable geometry), final step: per-channel
relocation of the DAS cable from the direct water wave of the air-gun shots of MROBS01 + MROBS02.

Input   ww_reduced_v1_<LINE>_*.npz of s1e_reduce_waterwave_v1 (newest file per line, --reduced glob
        in out/).  Times in those files are in the SEG-Y file time base; the per-shot sub-second
        start frac_s (header bytes 169-172) is stored with each shot and is added here.

Why differential times.  Absolute water-wave picks are not usable for relocation: the arrival is
a multi-cycle train (air-gun primary followed by stronger low-frequency bubble energy 0.1-0.2 s
later), so envelope / threshold / AIC picks jump between the primary and the bubble, and the jump
depends on the shot-channel distance (round-4 dev: absolute picks give 50-80 ms rms and a
distance-dependent bias that drives the inversion to an unphysical water velocity ~1.6 km/s).
Beyond ~3 km horizontal distance a faster seafloor-refracted arrival overtakes the direct wave.
Consecutive shots of one line (200 m apart) recorded on the SAME channel have almost the same
waveform, so their arrival-time DIFFERENCE is measured by waveform cross-correlation without
choosing a phase.  The differences along a line give the shape of the common-receiver
hyperbola, i.e. the channel position; the absolute clock and the phase definition cancel.

Method
  1  every pair of consecutive shots (shot numbers n, n+1, < --maxsep km apart) of one line;
     traces of the same channel with horizontal distance <= --hmax km (table at --s-ref);
     band --band; both traces aligned on t_pred = R(table f + s_ref) / --vref (frac corrected);
     normalised cross-correlation in --win, lag within +-maxlag, parabolic sub-sample;
     kept if cc >= --ccmin.  dt_obs = t_pred(n+1) - t_pred(n) + lag  (true-time difference)
  2  per channel: unknowns du (along the table route), dv (to the right of the route direction),
     dz (down), relative to the table position at row f + s_ref; model dt = (|p-S2| - |p-S1|)/vw;
     Gauss-Newton, weak priors (--prior km), 3-sigma (MAD) outlier rejection, a-priori pick
     sigma --sig s.  Solved for vw in --vw-scan; the reported solution uses --vw.
  3  checks (all printed and written):
       MROBS01-only vs MROBS02-only along-route shift (lateral/depth pinned, a single line
       cannot separate them); even vs odd shot pairs; vw scan; absolute times of the near-apex
       first-energy picks (threshold 0.5 of the 3-20 Hz envelope, D <= 1 km) against the
       relocated and the table geometry, per line.
  4  adopted geometry for every channel: table row f + s_ref, plus the relocation correction
     inside the adopted span: running median over --smooth channels of the resolved channels
     (both lines, every sigma < --sd-max km); the span is the longest contiguous stretch where
     >= --min-frac of the channels are resolved; outside it the edge correction is tapered to zero
     over --taper km.  Elsewhere the table position at f + s_ref.

Outputs (stamp = run time)
  out/cable_geometry_s1g_v1_<stamp>.csv     one row per channel of the geometry table (0.03-49.99 km)
  out/reloc_channels_s1g_v1_<stamp>.csv     per-channel solution (resolved and unresolved)
  out/reloc_s1g_v1_<stamp>.npz              differential times + all solutions
  out/reloc_s1g_v1_<stamp>.log              everything printed
  fig/reloc_s1g_v1_profile_<stamp>.png      du dv dz along the fibre, sigma, coverage
  fig/reloc_s1g_v1_map_<stamp>.png          map: table route at s_ref, adopted positions, shots
  fig/reloc_s1g_v1_checks_<stamp>.png       line split, even/odd, vw scan, absolute times
Read-only on the inputs; nothing is overwritten.
"""
import os
import sys
import glob
import argparse
import datetime as dt

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.signal import butter, sosfiltfilt, hilbert  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
from muroto_paths import P  # noqa: E402

P.use("study2")
ap = argparse.ArgumentParser(description="Per-channel cable relocation from water-wave differential times.")
ap.add_argument("--reduced", default="ww_reduced_v1_*.npz")
ap.add_argument("--s-ref", type=float, default=1.76)
ap.add_argument("--vref", type=float, default=1.48, help="km/s, only for aligning the windows")
ap.add_argument("--vw", type=float, default=1.48, help="km/s, water velocity of the reported solution")
ap.add_argument("--vw-scan", type=float, nargs="+", default=[1.46, 1.48, 1.50, 1.52, 1.54])
ap.add_argument("--hmax", type=float, default=2.5)
ap.add_argument("--band", type=float, nargs=2, default=[2.0, 20.0])
ap.add_argument("--win", type=float, nargs=2, default=[-0.35, 0.45])
ap.add_argument("--maxlag", type=float, default=0.06)
ap.add_argument("--maxsep", type=float, default=0.45)
ap.add_argument("--ccmin", type=float, default=0.7)
ap.add_argument("--prior", type=float, nargs=3, default=[1.0, 1.0, 0.5])
ap.add_argument("--sig", type=float, default=0.004)
ap.add_argument("--sd-max", type=float, default=0.08)
ap.add_argument("--smooth", type=int, default=51, help="channels in the running median (51 = 0.5 km)")
ap.add_argument("--min-frac", type=float, default=0.5, help="fraction of resolved channels for the adopted span")
ap.add_argument("--taper", type=float, default=0.5)
args = ap.parse_args()
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
A_, E2, LAT0, LON0 = 6378.137, 0.00669437999014, 33.2, 134.3
LINES = ("MROBS01", "MROBS02")
logf = open(P.out(f"reloc_s1g_v1_{stamp}.log"), "w")


def log(s=""):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


# ------------------------------------------------------------------ inputs and geometry
newest = {}
for fn in sorted(glob.glob(args.reduced if os.path.isabs(args.reduced) else P.out(args.reduced))):
    ln = str(np.load(fn)["s_line"][0])
    if ln not in newest or os.path.getmtime(fn) > os.path.getmtime(newest[ln]):
        newest[ln] = fn
if set(newest) != set(LINES):
    raise SystemExit(f"need reduced files of {LINES}, found {sorted(newest)}")
RD = {ln: np.load(fn) for ln, fn in newest.items()}
Z0 = RD["MROBS01"]
o = np.argsort(Z0["geo_fibre_km"])
GF, GLA, GLO = Z0["geo_fibre_km"][o], Z0["geo_lat"][o], Z0["geo_lon"][o]
GZ = np.abs(Z0["geo_depth_m"][o]) / 1000.0
log(f"s1g_relocate_waterwave_v1 {stamp}")
log(f"inputs: {[os.path.basename(v) for v in newest.values()]}")
log(f"s_ref {args.s_ref} km, vref {args.vref}, vw {args.vw} km/s, hmax {args.hmax} km, band {args.band} Hz, "
    f"win {args.win} s, maxlag {args.maxlag} s, ccmin {args.ccmin}")


def enu(lat, lon):
    phm = np.radians((np.asarray(lat) + LAT0) / 2.0)
    w = 1.0 - E2 * np.sin(phm) ** 2
    M, N = A_ * (1.0 - E2) / w ** 1.5, A_ / np.sqrt(w)
    return np.radians(np.asarray(lon) - LON0) * N * np.cos(phm), np.radians(np.asarray(lat) - LAT0) * M


def latlon(e, n):
    """inverse of enu (fixed-point, sub-metre)"""
    lat = LAT0 + np.degrees(n / 6371.0)
    lon = LON0 + np.degrees(e / (6371.0 * np.cos(np.radians(lat))))
    for _ in range(5):
        e1, n1 = enu(lat, lon)
        phm = np.radians((lat + LAT0) / 2.0)
        w = 1.0 - E2 * np.sin(phm) ** 2
        M, N = A_ * (1.0 - E2) / w ** 1.5, A_ / np.sqrt(w)
        lat = lat + np.degrees((n - n1) / M)
        lon = lon + np.degrees((e - e1) / (N * np.cos(phm)))
    return lat, lon


def table(f):
    e, n = enu(np.interp(f, GF, GLA), np.interp(f, GF, GLO))
    return e, n, np.interp(f, GF, GZ)


def tangent(f):
    e1, n1, _ = table(f - 0.01)
    e2, n2, _ = table(f + 0.01)
    ue, un = e2 - e1, n2 - n1
    L = np.hypot(ue, un)
    return ue / L, un / L


def bp(x, band, fs):
    sos = butter(4, [band[0] / (fs / 2), min(band[1] / (fs / 2), 0.95)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=1)


# ------------------------------------------------------------------ 1 differential times
DT = 0.002
GRID = np.arange(-0.9, 1.4, DT)
IW = np.flatnonzero((GRID >= args.win[0]) & (GRID <= args.win[1]))
NL = int(round(args.maxlag / DT))


def shot_block(R, k):
    fs = float(R["fs"])
    sel = np.flatnonzero(R["tr_shot"] == k)
    fib = np.round(R["tr_fibre"][sel], 3)
    se, sn = enu(R["s_lat"][k], R["s_lon"][k])
    e, n, z = table(fib + args.s_ref)
    h = np.hypot(e - se, n - sn)
    m = (h <= args.hmax) & ~(R["tr_bad"][sel] | R["tr_trunc"][sel])
    sel, fib, h, z = sel[m], fib[m], h[m], z[m]
    x = bp(R["data"][sel].astype(float) * R["tr_scale"][sel][:, None], args.band, fs)
    tp = np.sqrt(h ** 2 + z ** 2) / args.vref
    t0 = R["tr_tstart"][sel] + R["s_frac"][k] - tp
    G = np.array([np.interp(GRID, t0[i] + np.arange(x.shape[1]) / fs, x[i]) for i in range(sel.size)])
    return dict(fib=fib, h=h, tp=tp, G=G.reshape(-1, GRID.size), se=float(se), sn=float(sn))


D = {k: [] for k in ("line", "s1", "s2", "fib", "dt", "cc", "se1", "sn1", "se2", "sn2", "h1", "h2")}
for ln in LINES:
    R = RD[ln]
    order = np.argsort(R["s_shot"])
    cache = {}
    npair = 0
    for a, b in zip(order[:-1], order[1:]):
        if R["s_shot"][b] - R["s_shot"][a] != 1:
            continue
        for k in (a, b):
            if k not in cache:
                cache[k] = shot_block(R, k)
        A, B = cache[a], cache.get(b)
        cache.pop(a)
        if np.hypot(A["se"] - B["se"], A["sn"] - B["sn"]) > args.maxsep:
            continue
        com, ia, ib = np.intersect1d(A["fib"], B["fib"], return_indices=True)
        if com.size == 0:
            continue
        xa = A["G"][ia][:, IW]
        xa = xa - xa.mean(1, keepdims=True)
        xa /= np.linalg.norm(xa, axis=1, keepdims=True) + 1e-20
        C = []
        for L in range(-NL, NL + 1):
            xb = B["G"][ib][:, IW + L]
            xb = xb - xb.mean(1, keepdims=True)
            xb /= np.linalg.norm(xb, axis=1, keepdims=True) + 1e-20
            C.append((xa * xb).sum(1))
        C = np.array(C).T
        q = np.argmax(C, 1)
        r_ = np.arange(q.size)
        c = C[r_, q]
        qq = np.clip(q, 1, C.shape[1] - 2)
        y0, y1, y2 = C[r_, qq - 1], C[r_, qq], C[r_, qq + 1]
        den = y0 - 2 * y1 + y2
        d = np.where((q == qq) & (den < 0), 0.5 * (y0 - y2) / np.where(den < 0, den, -1), 0.0)
        lag = (q - NL + d) * DT
        ok = (c >= args.ccmin) & (q > 0) & (q < C.shape[1] - 1)
        n = int(ok.sum())
        npair += 1
        for key, v in (("line", [ln] * n), ("s1", [int(R["s_shot"][a])] * n), ("s2", [int(R["s_shot"][b])] * n),
                       ("fib", com[ok]), ("dt", (B["tp"][ib] - A["tp"][ia] + lag)[ok]), ("cc", c[ok]),
                       ("se1", np.full(n, A["se"])), ("sn1", np.full(n, A["sn"])), ("se2", np.full(n, B["se"])),
                       ("sn2", np.full(n, B["sn"])), ("h1", A["h"][ia][ok]), ("h2", B["h"][ib][ok])):
            D[key].append(np.asarray(v))
    log(f"[1] {ln}: {R['s_shot'].size} shots, {npair} consecutive pairs used")
D = {k: np.concatenate(v) for k, v in D.items()}
for ln in LINES:
    m = D["line"] == ln
    log(f"[1] {ln}: {m.sum()} differential times (cc >= {args.ccmin}), median cc {np.median(D['cc'][m]):.3f}, "
        f"fibre {D['fib'][m].min():.2f}-{D['fib'][m].max():.2f} km")


# ------------------------------------------------------------------ 2 per-channel solver
def solve(Dd, vw, lines=LINES, prior=args.prior, minn=6):
    sel = np.isin(Dd["line"], lines)
    o_ = np.flatnonzero(sel)[np.argsort(Dd["fib"][sel], kind="stable")]
    fs_ = Dd["fib"][o_]
    res = {}
    for f in np.unique(fs_):
        k = o_[np.searchsorted(fs_, f):np.searchsorted(fs_, f, side="right")]
        if k.size < minn:
            continue
        e0, n0, z0 = table(f + args.s_ref)
        ue, un = tangent(f + args.s_ref)
        p = np.zeros(3)
        pr = np.asarray(prior, float)
        for _ in range(10):
            e, n, z = e0 + p[0] * ue + p[1] * un, n0 + p[0] * un - p[1] * ue, z0 + p[2]
            R1 = np.sqrt((e - Dd["se1"][k]) ** 2 + (n - Dd["sn1"][k]) ** 2 + z ** 2)
            R2 = np.sqrt((e - Dd["se2"][k]) ** 2 + (n - Dd["sn2"][k]) ** 2 + z ** 2)
            r = Dd["dt"][k] - (R2 - R1) / vw

            def g(se, sn, Rr):
                return np.column_stack([((e - se) * ue + (n - sn) * un) / Rr,
                                        ((e - se) * un - (n - sn) * ue) / Rr, z / Rr]) / vw
            J = g(Dd["se2"][k], Dd["sn2"][k], R2) - g(Dd["se1"][k], Dd["sn1"][k], R1)
            s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-4
            w = (np.abs(r) <= max(3 * s, 0.008)).astype(float)
            Am = np.vstack([J * np.sqrt(w)[:, None] / args.sig, np.diag(1 / pr)])
            y = np.concatenate([r * np.sqrt(w) / args.sig, -p / pr])
            p = p + np.linalg.lstsq(Am, y, rcond=None)[0]
        cov = np.linalg.inv(Am.T @ Am)
        res[float(f)] = dict(p=p, sd=np.sqrt(np.diag(cov)), rms=np.sqrt(np.sum(w * r ** 2) / max(w.sum(), 1)),
                             chi=float(np.sum(w * r ** 2)), nw=float(w.sum()), e=e, n=n, z=z,
                             n01=int(((Dd["line"][k] == "MROBS01") & (w > 0)).sum()),
                             n02=int(((Dd["line"][k] == "MROBS02") & (w > 0)).sum()))
    return res


def arr(res, key):
    f = np.array(sorted(res))
    return f, np.array([res[x][key] for x in f])


log("\n[2] water-velocity scan (joint solution, all channels)")
scan = []
for vw in args.vw_scan:
    rs = solve(D, vw)
    chi = sum(r["chi"] for r in rs.values())
    nw = sum(r["nw"] for r in rs.values())
    scan.append((vw, 1000 * np.sqrt(chi / nw), nw))
    log(f"    vw {vw:.2f}: rms {1000 * np.sqrt(chi / nw):.2f} ms over {nw:.0f} kept differences")
sol = solve(D, args.vw)
f_all, p_all = arr(sol, "p")
_, sd_all = arr(sol, "sd")
_, rms_all = arr(sol, "rms")
n01 = np.array([sol[x]["n01"] for x in f_all])
n02 = np.array([sol[x]["n02"] for x in f_all])
resolved = (sd_all.max(1) < args.sd_max) & (n01 >= 5) & (n02 >= 5)
log(f"\n[2] solution at vw {args.vw}: {f_all.size} channels with >= 6 differences, "
    f"{resolved.sum()} resolved (both lines >= 5, every sigma < {args.sd_max} km)")
if resolved.sum() == 0:
    raise SystemExit("no resolved channel")
fr = f_all[resolved]
log(f"    resolved span {fr.min():.2f}-{fr.max():.2f} km; per-km medians (resolved channels):")
for a in np.arange(np.floor(fr.min()), np.ceil(fr.max())):
    m = resolved & (f_all >= a) & (f_all < a + 1)
    if m.sum():
        log(f"    {a:4.0f}-{a + 1:<4.0f} n {m.sum():3d}  du {1000 * np.median(p_all[m, 0]):+5.0f} m  "
            f"dv {1000 * np.median(p_all[m, 1]):+5.0f} m  dz {1000 * np.median(p_all[m, 2]):+5.0f} m  "
            f"sigma {np.round(1000 * np.median(sd_all[m], 0)).astype(int)} m  rms {1000 * np.median(rms_all[m]):.1f} ms")

# ------------------------------------------------------------------ 3 checks
log("\n[3a] single-line solutions (lateral and depth pinned to the table: prior 0.05 km)")
s1 = solve(D, args.vw, lines=("MROBS01",), prior=(1.0, 0.05, 0.05))
s2 = solve(D, args.vw, lines=("MROBS02",), prior=(1.0, 0.05, 0.05))
f1, p1 = arr(s1, "p")
f2, p2 = arr(s2, "p")
com, i1, i2 = np.intersect1d(f1, f2, return_indices=True)
dd = p1[i1, 0] - p2[i2, 0]
log(f"    channels with both: {com.size}; along shift MROBS01 - MROBS02: median {1000 * np.median(dd):+.0f} m, "
    f"MAD {1000 * 1.4826 * np.median(np.abs(dd - np.median(dd))):.0f} m")
log("\n[3b] even vs odd shot pairs (joint)")
ev = D["s1"] % 2 == 0
se_ = solve({k: v[ev] for k, v in D.items()}, args.vw, minn=4)
so_ = solve({k: v[~ev] for k, v in D.items()}, args.vw, minn=4)
fe, pe = arr(se_, "p")
_, sde = arr(se_, "sd")
fo, po = arr(so_, "p")
_, sdo = arr(so_, "sd")
com_eo, ie, io = np.intersect1d(fe, fo, return_indices=True)
eo = {}
for j, nm in enumerate(("du", "dv", "dz")):
    g_ = (sde[ie, j] < 0.1) & (sdo[io, j] < 0.1)
    d_ = pe[ie, j][g_] - po[io, j][g_]
    eo[nm] = (com_eo[g_], d_)
    log(f"    {nm}: {g_.sum()} channels, even - odd median {1000 * np.median(d_):+.0f} m, "
        f"MAD {1000 * 1.4826 * np.median(np.abs(d_ - np.median(d_))):.0f} m (single channel, before smoothing)")

# ------------------------------------------------------------------ 4 adopted geometry
# running median over +-half_w km of the resolved channels; valid where >= --min-frac of the
# channels in that window are resolved; the adopted span is the longest contiguous valid stretch
FIB = np.round(GF, 3)
half_w = 0.005 * args.smooth
fa = f_all[resolved]
cnt_all = np.array([np.sum(np.abs(f_all - x) <= half_w) for x in FIB])
cnt_res = np.array([np.sum(np.abs(fa - x) <= half_w) for x in FIB])
valid = (cnt_res >= args.min_frac * (2 * half_w / 0.01 + 1)) & (cnt_res >= 0.5 * np.maximum(cnt_all, 1))
runs, cur = [], None
for i, v in enumerate(valid):
    if v and cur is None:
        cur = i
    if (not v or i == valid.size - 1) and cur is not None:
        runs.append((cur, i if v else i - 1))
        cur = None
if not runs:
    raise SystemExit("no contiguous resolved span")
r0, r1 = max(runs, key=lambda r: r[1] - r[0])
span = (FIB[r0], FIB[r1])
CUT = np.zeros((FIB.size, 3))
for i in range(r0, r1 + 1):
    m = np.abs(fa - FIB[i]) <= half_w
    CUT[i] = np.median(p_all[resolved][m], axis=0)
inside = (FIB >= span[0]) & (FIB <= span[1])
tap = np.clip(1.0 - np.maximum(span[0] - FIB, FIB - span[1]) / args.taper, 0.0, 1.0)
tap[inside] = 1.0
lo_, hi_ = CUT[r0].copy(), CUT[r1].copy()
CUT[FIB < span[0]] = lo_ * tap[FIB < span[0], None]
CUT[FIB > span[1]] = hi_ * tap[FIB > span[1], None]
log(f"\n[4] adopted span (running median +-{half_w:.2f} km, >= {args.min_frac:.0%} of channels resolved): "
    f"{span[0]:.2f}-{span[1]:.2f} km, tapered to zero over {args.taper} km outside")
row = FIB + args.s_ref
off = row > GF.max()
e0, n0, z0 = table(np.minimum(row, GF.max()))
ue, un = tangent(np.minimum(row, GF.max() - 0.011))
E = e0 + CUT[:, 0] * ue + CUT[:, 1] * un
N = n0 + CUT[:, 0] * un - CUT[:, 1] * ue
Zd = z0 + CUT[:, 2]
lat, lon = latlon(E, N)
lat0_, lon0_ = latlon(e0, n0)
flag = np.where(off, "beyond_table", np.where(inside, "relocated", np.where(tap > 0, "taper", "table")))
gfn = P.out(f"cable_geometry_s1g_v1_{stamp}.csv")
with open(gfn, "w") as fh:
    fh.write(f"# s1g_relocate_waterwave_v1 {stamp}: adopted channel geometry. Channel at observed fibre f sits at "
             f"table row f + {args.s_ref} km, plus the water-wave relocation correction (du along route, dv right "
             f"of route, dz down; m) where resolved ({span[0]:.2f}-{span[1]:.2f} km, running median {2 * half_w:.2f} km, "
             f"taper {args.taper} km). vw {args.vw} km/s.\n")
    fh.write("fibre_km,table_row_km,lat_table,lon_table,depth_table_m,du_m,dv_m,dz_m,lat,lon,depth_m,flag\n")
    for i in range(FIB.size):
        fh.write(f"{FIB[i]:.3f},{row[i]:.3f},{lat0_[i]:.6f},{lon0_[i]:.6f},{1000 * z0[i]:.1f},{1000 * CUT[i, 0]:.1f},"
                 f"{1000 * CUT[i, 1]:.1f},{1000 * CUT[i, 2]:.1f},{lat[i]:.6f},{lon[i]:.6f},{1000 * Zd[i]:.1f},{flag[i]}\n")
cfn = P.out(f"reloc_channels_s1g_v1_{stamp}.csv")
with open(cfn, "w") as fh:
    fh.write("fibre_km,du_m,dv_m,dz_m,sd_du_m,sd_dv_m,sd_dz_m,rms_ms,n_diff_MROBS01,n_diff_MROBS02,resolved\n")
    for i in range(f_all.size):
        fh.write(f"{f_all[i]:.3f},{1000 * p_all[i, 0]:.1f},{1000 * p_all[i, 1]:.1f},{1000 * p_all[i, 2]:.1f},"
                 f"{1000 * sd_all[i, 0]:.1f},{1000 * sd_all[i, 1]:.1f},{1000 * sd_all[i, 2]:.1f},{1000 * rms_all[i]:.2f},"
                 f"{n01[i]},{n02[i]},{int(resolved[i])}\n")
log(f"    adopted geometry: {np.sum(flag == 'relocated')} relocated, {np.sum(flag == 'taper')} taper, "
    f"{np.sum(flag == 'table')} table, {np.sum(flag == 'beyond_table')} beyond the table end")
mres = flag == "relocated"
log(f"    smoothed correction in the relocated span: du {1000 * CUT[mres, 0].min():+.0f}..{1000 * CUT[mres, 0].max():+.0f} m, "
    f"dv {1000 * CUT[mres, 1].min():+.0f}..{1000 * CUT[mres, 1].max():+.0f} m, "
    f"dz {1000 * CUT[mres, 2].min():+.0f}..{1000 * CUT[mres, 2].max():+.0f} m")

# ------------------------------------------------------------------ 3c absolute times
log("\n[3c] absolute near-apex times (first energy: 0.5 x max of the 3-20 Hz envelope, D <= 1 km, "
    "continuity-checked), residual = pick - R/vw")
ab = {k: [] for k in ("line", "fib", "rt", "ra")}
for ln in LINES:
    R = RD[ln]
    fs = float(R["fs"])
    for k in range(R["s_shot"].size):
        sel = np.flatnonzero(R["tr_shot"] == k)
        fib = R["tr_fibre"][sel]
        se, sn = enu(R["s_lat"][k], R["s_lon"][k])
        e, n, z = table(fib + args.s_ref)
        h = np.hypot(e - se, n - sn)
        m = (h <= 1.0) & ~(R["tr_bad"][sel] | R["tr_trunc"][sel])
        if m.sum() < 20:
            continue
        sel, fib, h, z, e, n = sel[m], fib[m], h[m], z[m], e[m], n[m]
        x = bp(R["data"][sel].astype(float) * R["tr_scale"][sel][:, None], (3.0, 20.0), fs)
        env = np.abs(hilbert(x, axis=1))
        tp = np.sqrt(h ** 2 + z ** 2) / args.vref
        rel = R["tr_tstart"][sel][:, None] + np.arange(x.shape[1]) / fs + R["s_frac"][k] - tp[:, None]
        w = (rel >= -0.6) & (rel <= 0.8)
        en = np.where(w, env, 0)
        en /= en.max(1, keepdims=True) + 1e-20
        pk = np.full(sel.size, np.nan)
        for i in range(sel.size):
            j = np.flatnonzero(en[i] >= 0.5)
            if j.size and j[0] > 0:
                j = j[0]
                pk[i] = rel[i, j - 1] + (0.5 - en[i, j - 1]) / (en[i, j] - en[i, j - 1]) / fs
        med = np.array([np.nanmedian(pk[max(0, i - 10):i + 11]) for i in range(pk.size)])
        ok = np.isfinite(pk) & (np.abs(pk - med) <= 0.04)
        t_abs = tp + pk
        ee, nn, zz = np.interp(fib, FIB, E), np.interp(fib, FIB, N), np.interp(fib, FIB, Zd)
        inr = (fib >= span[0]) & (fib <= span[1])
        ok &= inr
        rt = t_abs - np.sqrt(h ** 2 + z ** 2) / args.vw
        ra = t_abs - np.sqrt((ee - se) ** 2 + (nn - sn) ** 2 + zz ** 2) / args.vw
        ab["line"] += [ln] * int(ok.sum())
        ab["fib"].append(fib[ok])
        ab["rt"].append(rt[ok])
        ab["ra"].append(ra[ok])
ab = {k: (np.concatenate(v) if k != "line" else np.array(v)) for k, v in ab.items()}
absum = {}
for ln in LINES:
    m = ab["line"] == ln
    if m.sum() == 0:
        continue
    mt, ma = np.median(ab["rt"][m]), np.median(ab["ra"][m])
    absum[ln] = (mt, ma)
    log(f"    {ln}: {m.sum()} picks in the relocated span; median residual table {1000 * mt:+.0f} ms, "
        f"adopted {1000 * ma:+.0f} ms (MAD {1000 * 1.4826 * np.median(np.abs(ab['ra'][m] - ma)):.0f} ms)")
if len(absum) == 2:
    log(f"    line difference MROBS01 - MROBS02: table {1000 * (absum['MROBS01'][0] - absum['MROBS02'][0]):+.0f} ms, "
        f"adopted {1000 * (absum['MROBS01'][1] - absum['MROBS02'][1]):+.0f} ms")

np.savez(P.out(f"reloc_s1g_v1_{stamp}.npz"), **{f"diff_{k}": v for k, v in D.items()},
         fibre=f_all, p=p_all, sd=sd_all, rms=rms_all, n01=n01, n02=n02, resolved=resolved,
         line1_fibre=f1, line1_p=p1, line2_fibre=f2, line2_p=p2, vw_scan=np.array(scan),
         adopted_fibre=FIB, adopted_cor=CUT, adopted_flag=flag,
         abs_line=ab["line"], abs_fibre=ab["fib"], abs_res_table=ab["rt"], abs_res_adopted=ab["ra"])

# ------------------------------------------------------------------ figures
x0, x1 = max(span[0] - 4, 4), min(span[1] + 6, 50)
fig, axs = plt.subplots(4, 1, figsize=(16, 15), sharex=True)
for j, nm in enumerate(("du (along route, m)", "dv (right of route, m)", "dz (down, m)")):
    ax = axs[j]
    ok_ = sd_all[:, j] < 0.15
    ax.errorbar(f_all[ok_ & ~resolved], 1000 * p_all[ok_ & ~resolved, j], 1000 * sd_all[ok_ & ~resolved, j],
                fmt=".", color="0.7", ms=2, lw=0.3, label="channel, not resolved")
    ax.errorbar(f_all[resolved], 1000 * p_all[resolved, j], 1000 * sd_all[resolved, j], fmt=".", color="C0",
                ms=2, lw=0.3, label="channel, resolved")
    ax.plot(FIB, 1000 * CUT[:, j], "r-", lw=2, label="adopted correction")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel(nm)
    ax.set_ylim(-400, 400)
    ax.grid(True, lw=0.4)
axs[0].legend(loc="upper right", fontsize=9)
axs[0].set_title(f"Water-wave relocation relative to table row f + {args.s_ref} km (vw {args.vw} km/s); "
                 f"adopted span {span[0]:.2f}-{span[1]:.2f} km")
axs[3].plot(f_all, n01, ".", ms=2, label="MROBS01 differences kept")
axs[3].plot(f_all, n02, ".", ms=2, label="MROBS02 differences kept")
axs[3].set_ylabel("count per channel")
axs[3].legend(fontsize=9)
axs[3].grid(True, lw=0.4)
axs[3].set_xlabel("observed fibre km")
axs[3].set_xlim(x0, x1)
fig.tight_layout()
fig.savefig(P.fig(f"reloc_s1g_v1_profile_{stamp}.png"), dpi=110)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(18, 9))
for a_, lim in zip(ax, (None, (span[0] - 1, span[1] + 1))):
    te, tn, _ = table(GF)
    a_.plot(te, tn, "0.6", lw=1, label="geometry table route")
    for ln, c in zip(LINES, ("C1", "C2")):
        se, sn = enu(RD[ln]["s_lat"], RD[ln]["s_lon"])
        a_.plot(se, sn, ".", color=c, ms=3, label=f"{ln} shots (D <= 10 km)")
    mm = flag != "beyond_table"
    a_.plot(E[mm], N[mm], "k-", lw=0.8, label=f"adopted (row f + {args.s_ref:g} + correction)")
    a_.plot(E[mres], N[mres], "r-", lw=2, label="relocated span")
    for fk in range(0, 50, 2):
        i = np.argmin(np.abs(FIB - fk))
        if not off[i]:
            a_.annotate(f"{fk}", (E[i], N[i]), fontsize=7)
    if lim:
        j0, j1 = np.searchsorted(FIB, lim[0]), np.searchsorted(FIB, lim[1])
        a_.set_xlim(E[j0:j1].min() - 3, E[j0:j1].max() + 3)
        a_.set_ylim(N[j0:j1].min() - 3, N[j0:j1].max() + 3)
    a_.set_aspect("equal")
    a_.set_xlabel(f"east km (from {LON0} E)")
    a_.set_ylabel(f"north km (from {LAT0} N)")
    a_.grid(True, lw=0.4)
ax[0].legend(fontsize=8)
ax[0].set_title("map (numbers: observed fibre km)")
ax[1].set_title("relocated span")
fig.tight_layout()
fig.savefig(P.fig(f"reloc_s1g_v1_map_{stamp}.png"), dpi=100)
plt.close(fig)

fig, axs = plt.subplots(2, 2, figsize=(16, 11))
axs[0, 0].plot(com, 1000 * p1[i1, 0], ".", ms=2, label="MROBS01 only")
axs[0, 0].plot(com, 1000 * p2[i2, 0], ".", ms=2, label="MROBS02 only")
axs[0, 0].set_ylim(-400, 400)
axs[0, 0].set_ylabel("du (m)")
axs[0, 0].set_title(f"along-route shift from each line alone: median difference {1000 * np.median(dd):+.0f} m")
axs[0, 0].legend()
for nm, c in zip(("du", "dv", "dz"), ("C0", "C1", "C2")):
    axs[0, 1].plot(eo[nm][0], 1000 * eo[nm][1], ".", ms=2, color=c, label=nm)
axs[0, 1].set_ylim(-400, 400)
axs[0, 1].set_ylabel("even - odd (m)")
axs[0, 1].set_title("even vs odd shot pairs, single channels")
axs[0, 1].legend()
sc = np.array(scan)
axs[1, 0].plot(sc[:, 0], sc[:, 1], "o-")
axs[1, 0].set_xlabel("vw (km/s)")
axs[1, 0].set_ylabel("rms of kept differences (ms)")
axs[1, 0].set_title("water-velocity scan")
for ln, c in zip(LINES, ("C1", "C2")):
    m = ab["line"] == ln
    axs[1, 1].plot(ab["fib"][m], 1000 * ab["rt"][m], ".", ms=1, color=c, alpha=0.25)
    axs[1, 1].plot(ab["fib"][m], 1000 * ab["ra"][m], ".", ms=1, color=c)
    if ln in absum:
        axs[1, 1].axhline(1000 * absum[ln][1], color=c, lw=1.5,
                          label=f"{ln}: adopted {1000 * absum[ln][1]:+.0f} ms (table {1000 * absum[ln][0]:+.0f}, faint)")
axs[1, 1].set_ylim(-250, 250)
axs[1, 1].set_ylabel("first-energy pick - R/vw (ms)")
axs[1, 1].set_title("absolute near-apex times (D <= 1 km)")
axs[1, 1].legend(fontsize=8)
for a_ in axs.flat:
    a_.grid(True, lw=0.4)
for a_ in (axs[0, 0], axs[0, 1], axs[1, 1]):
    a_.set_xlabel("observed fibre km")
fig.tight_layout()
fig.savefig(P.fig(f"reloc_s1g_v1_checks_{stamp}.png"), dpi=110)
plt.close(fig)
log(f"\nwrote {gfn}\nwrote {cfn}\nwrote {P.out(f'reloc_s1g_v1_{stamp}.npz')}")
for nm in ("profile", "map", "checks"):
    log(f"wrote {P.fig(f'reloc_s1g_v1_{nm}_{stamp}.png')}")
log("===== RELOC DONE")
logf.close()
