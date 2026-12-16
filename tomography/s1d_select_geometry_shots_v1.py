#!/usr/bin/env python3
"""s1d_select_geometry_shots_v1.py -- Study 2, Stage 1 round 3: choose shots of both source
lines whose water-wave apex (foot of the perpendicular from the shot to the cable) is spread
along the whole cable, and write ONE batch script that extracts and exports them.

Purpose of round 3: s along the whole cable (not only 13.5-21 km), the residual clock
(MROBS02 shots almost above the cable: apex time ~ depth / vw + clock, insensitive to s and to
lateral route error), and the lateral route error (MROBS01 shots ~2.3 km off the cable: their
apex time depends on the true minimum distance).

Selection (read-only):
  shots     muroto_paths.load_shots(line) for each --lines; shots marked covered = 0 in the
            --session-map CSV (s0f_shot_session_map_v1 output) are skipped
  foot      channel at minimum horizontal distance, cable placed at table row f + --s-ref
  targets   observed fibre --from, --from + --step, ... --to; per line and target the shot with
            |foot - target| <= --tol and the smallest horizontal distance D <= --dmax
  window    fibre [foot - --half, foot + --half] clipped to [4.0, 49.9] km
Writes:
  study2_tomo/out/geom_shots_v1_<stamp>.csv                one row per selected shot
  study2_tomo/code/run_geom_export_v1_<stamp>.sh           batch script (extract if missing, export)
The batch script refuses to start with less than --min-free-gb free in $HOME, never overwrites
a cache (clean_gather_v8 rule), and prints ALL DONE at the end.
"""
import os
import sys
import csv
import argparse
import datetime as dt

import numpy as np

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
from muroto_paths import P, load_shots  # noqa: E402

P.use("study2")
ap = argparse.ArgumentParser(description="Select geometry shots along the cable and write a batch script.")
ap.add_argument("--lines", nargs="+", default=["MROBS01", "MROBS02"])
ap.add_argument("--session-map", default="", help="shot_session_map_v1_*.csv; uncovered shots are skipped")
ap.add_argument("--s-ref", type=float, default=1.76, help="km, cable position used to find the foot")
ap.add_argument("--from", dest="f_from", type=float, default=5.0)
ap.add_argument("--to", dest="f_to", type=float, default=45.0)
ap.add_argument("--step", type=float, default=2.0)
ap.add_argument("--tol", type=float, default=1.0)
ap.add_argument("--dmax", type=float, default=8.0, help="km, largest horizontal shot-cable distance")
ap.add_argument("--half", type=float, default=8.0, help="km of fibre each side of the foot")
ap.add_argument("--post", type=float, default=12.0, help="s, extraction window after the shot")
ap.add_argument("--twin", type=float, nargs=2, default=[-1.0, 10.0], help="s, exported window")
ap.add_argument("--band", type=float, nargs=2, default=[2.0, 25.0])
ap.add_argument("--fs-out", type=float, default=62.5)
ap.add_argument("--cache-tag", default="g12")
ap.add_argument("--min-free-gb", type=float, default=5.0)
args = ap.parse_args()
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")

g = np.genfromtxt(P.require(P.geometry("muroto_das_channel_geometry.csv")),
                  delimiter=",", names=True, dtype=None, encoding="utf-8")
o = np.argsort(g["fibre_km"].astype(float))
GF = g["fibre_km"].astype(float)[o]
GLA, GLO = g["lat"].astype(float)[o], g["lon"].astype(float)[o]
A_, E2 = 6378.137, 0.00669437999014
FIB = np.round(np.arange(4.0, 49.9001, 0.01), 3)


def horiz(lat0, lon0, s):
    f = FIB + s
    la, lo = np.interp(f, GF, GLA), np.interp(f, GF, GLO)
    phm = np.radians((la + lat0) / 2.0)
    w = 1.0 - E2 * np.sin(phm) ** 2
    M, N = A_ * (1.0 - E2) / w ** 1.5, A_ / np.sqrt(w)
    return np.hypot(np.radians(lo - lon0) * N * np.cos(phm), np.radians(la - lat0) * M)


covered = None
if args.session_map:
    covered = {}
    with open(P.require(args.session_map)) as fh:
        for r in csv.DictReader(fh):
            covered[(r["line"], int(r["shot"]))] = (r["covered"] == "1", r["session"], r["frac_s"])

cand = []
for line in args.lines:
    for r in load_shots(line, quiet=False):
        key = (line, r["shot"])
        if covered is not None and (key not in covered or not covered[key][0]):
            continue
        h = horiz(r["lat"], r["lon"], args.s_ref)
        i = int(np.argmin(h))
        sess, frac = (covered[key][1], covered[key][2]) if covered else ("", "")
        cand.append(dict(line=line, shot=r["shot"], t=r["t"], lat=r["lat"], lon=r["lon"],
                         foot=float(FIB[i]), D=float(h[i]), session=sess, frac_s=frac))
print(f"{len(cand)} candidate shots")

targets = np.round(np.arange(args.f_from, args.f_to + 1e-9, args.step), 3)
sel, used, gaps = [], set(), []
for line in args.lines:
    cl = [c for c in cand if c["line"] == line]
    for tg in targets:
        ok = [c for c in cl if abs(c["foot"] - tg) <= args.tol and c["D"] <= args.dmax
              and (c["line"], c["shot"]) not in used]
        if not ok:
            gaps.append((line, tg))
            continue
        c = min(ok, key=lambda c: (round(c["D"], 2), abs(c["foot"] - tg)))
        used.add((c["line"], c["shot"]))
        lo, hi = max(4.0, c["foot"] - args.half), min(49.9, c["foot"] + args.half)
        sel.append(dict(c, target=tg, win_lo=round(lo, 2), win_hi=round(hi, 2)))

fn = P.out(f"geom_shots_v1_{stamp}.csv")
with open(fn, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["line", "shot", "shot_time_utc", "lat", "lon", "session", "frac_s", "target_km",
                "foot_km_at_s_ref", "D_km", "win_lo_km", "win_hi_km"])
    for c in sel:
        w.writerow([c["line"], c["shot"], c["t"].strftime("%Y-%m-%d %H:%M:%S.%f"), f"{c['lat']:.6f}",
                    f"{c['lon']:.6f}", c["session"], c["frac_s"], c["target"], f"{c['foot']:.2f}",
                    f"{c['D']:.3f}", c["win_lo"], c["win_hi"]])

print(f"\nselected {len(sel)} shots (s_ref {args.s_ref} km, D <= {args.dmax} km)")
print(f"{'line':<8} {'shot':>5} {'target':>6} {'foot':>6} {'D km':>6}  window km      session / offset")
for c in sel:
    print(f"{c['line']:<8} {c['shot']:>5} {c['target']:>6.1f} {c['foot']:>6.2f} {c['D']:>6.2f}  "
          f"{c['win_lo']:5.1f}-{c['win_hi']:<5.1f}  {c['session']} {c['frac_s']}")
print(f"\ntargets with no shot (no foot within {args.tol} km at D <= {args.dmax} km): {len(gaps)}")
for line in args.lines:
    print(f"  {line}: {[t for l, t in gaps if l == line]}")

sh = P.code(f"run_geom_export_v1_{stamp}.sh") if hasattr(P, "code") else f"run_geom_export_v1_{stamp}.sh"
with open(sh, "w") as fh:
    fh.write("#!/bin/bash\n")
    fh.write(f"# written by s1d_select_geometry_shots_v1.py {stamp}: {len(sel)} shots\n")
    fh.write("cd ~/Base/JAMSTEC/muroto/study2_tomo/code || exit 1\n")
    fh.write(f"avail=$(df --output=avail -k ~ | tail -1)\n")
    fh.write(f"need=$(( {int(args.min_free_gb * 1024 * 1024)} ))\n")
    fh.write('if [ "$avail" -lt "$need" ]; then echo "ABORT: only $((avail/1024/1024)) GB free in ~, need '
             f'{args.min_free_gb:g} GB"; exit 1; fi\n')
    fh.write('echo "free space OK: $((avail/1024/1024)) GB"\n')
    fh.write("n_ok=0; n_fail=0\n")
    for c in sel:
        tn0, tn1 = int(round(c["win_lo"] * 1000)), int(round(c["win_hi"] * 1000))
        cache = f"~/Base/JAMSTEC/muroto/common/cache/csg_{c['line']}_{c['shot']}_{args.cache_tag}.npz"
        fh.write(f'\necho "===== {c["line"]} {c["shot"]}  foot {c["foot"]:.2f} km  D {c["D"]:.2f} km  $(date +%H:%M:%S)"\n')
        fh.write(f"if [ ! -f {cache} ]; then\n")
        fh.write(f"  python3 clean_gather_v8.py --line {c['line']} --shot {c['shot']} --tn0 {tn0} --tn1 {tn1} "
                 f"--pre 1 --post {args.post:g} --despike-nsig 0 --cache-tag {args.cache_tag}\n")
        fh.write("fi\n")
        fh.write(f"if python3 s1c_export_excerpt_v2.py --shots {c['line']}:{c['shot']} --cache-tag {args.cache_tag} "
                 f"--win-km {c['win_lo']} {c['win_hi']} --twin {args.twin[0]:g} {args.twin[1]:g} "
                 f"--band {args.band[0]:g} {args.band[1]:g} --fs-out {args.fs_out:g} "
                 f"--tag geo_{c['line']}_{c['shot']}; then n_ok=$((n_ok+1)); else n_fail=$((n_fail+1)); "
                 f'echo "FAILED {c["line"]} {c["shot"]}"; fi\n')
    fh.write('\necho "===== ALL DONE $(date +%H:%M:%S): exported $n_ok, failed $n_fail"\n')
os.chmod(sh, 0o755)
print(f"\nwrote {fn}\nwrote {sh}")
