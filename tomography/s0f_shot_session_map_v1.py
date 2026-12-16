#!/usr/bin/env python3
"""s0f_shot_session_map_v1.py -- Study 2, Stage 1: for every shot of the source lines, which
SEG-Y recording session holds it, is its record window fully recorded, and what is the
sub-second file-start offset (trace-header bytes 169-172, microseconds) to add to its times.

Why: R1-3 showed bytes 169-172 = sub-second start of each file, per session (Active3 0.464 s,
Active2 0.228 s then 0.590 s after a restart, ...).  The tomography will use many shots of
MROBS01 and MROBS02 recorded on different days; each needs its own offset.

Read-only.  Reads file NAMES under the SEG-Y root, plus the 3600 + 240 header bytes of only
those files that contain a shot.
  shot table : muroto_paths.load_shots(line)  (canonical tables, QC rules, blacklist applied)
  file start : integer second from the file name; duration = ns x dt from its binary header
  coverage   : [shot - --pre, shot + --post] lies in consecutive files of ONE session, no gap
Outputs:
  study2_tomo/out/shot_session_map_v1_<lines>_<stamp>.csv   one row per shot
  terminal: per line x session -- shot count, offset values, shots not fully recorded
"""
import os
import re
import sys
import csv
import struct
import argparse
import datetime as dt
from collections import defaultdict

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
from muroto_paths import P, load_shots  # noqa: E402

P.use("study2")
ap = argparse.ArgumentParser(description="Shot -> recording session and sub-second offset (read-only).")
ap.add_argument("--lines", nargs="+", default=["MROBS01", "MROBS02"])
ap.add_argument("--segy-dir", default=getattr(P, "segy", None))
ap.add_argument("--pre", type=float, default=1.0, help="s before the shot that must be recorded")
ap.add_argument("--post", type=float, default=30.0, help="s after the shot that must be recorded")
ap.add_argument("--tag", default="")
args = ap.parse_args()
if not args.segy_dir or not os.path.isdir(args.segy_dir):
    raise SystemExit(f"SEG-Y root not found: {args.segy_dir}  (pass --segy-dir)")
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")

NAME_RE = re.compile(r"_(\d{4})-(\d{2})-(\d{2})T(\d{2})[_:]?(\d{2})[_:]?(\d{2})Z")
files = []
for root, _, names in os.walk(args.segy_dir):
    for nm in names:
        if not nm.lower().endswith((".sgy", ".segy")):
            continue
        m = NAME_RE.search(nm)
        if not m:
            continue
        i = nm.find("_20")
        files.append((dt.datetime(*map(int, m.groups())), nm[:i] if i > 0 else "UNKNOWN",
                      os.path.join(root, nm)))
if not files:
    raise SystemExit(f"no SEG-Y file names with a parsable time under {args.segy_dir}")
files.sort()
starts = [f[0] for f in files]
print(f"SEG-Y root {args.segy_dir}: {len(files)} files with a time in the name")

_hdr = {}


def header(path):
    """(duration_s, frac_us, ns, dt_us) from the binary header and the first trace header."""
    if path not in _hdr:
        with open(path, "rb") as fh:
            fh.seek(3200)
            bh = fh.read(400)
            dt_us = struct.unpack(">h", bh[16:18])[0]
            ns = struct.unpack(">H", bh[20:22])[0]
            next_hdr = max(struct.unpack(">h", bh[304:306])[0], 0)
            fh.seek(3600 + next_hdr * 3200)
            th = fh.read(240)
        frac = struct.unpack(">I", th[168:172])[0] if len(th) == 240 else -1
        _hdr[path] = (ns * dt_us / 1e6, frac, ns, dt_us)
    return _hdr[path]


def locate(t):
    """index of the last file starting at or before t (integer-second start from the name)."""
    lo, hi = 0, len(starts)
    while lo < hi:
        mid = (lo + hi) // 2
        if starts[mid] <= t:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


rows = []
for line in args.lines:
    for r in load_shots(line, quiet=False):
        t = r["t"]
        a, b = t - dt.timedelta(seconds=args.pre), t + dt.timedelta(seconds=args.post)
        i0 = locate(a)
        note, sess, frac, fname, nfile = "", "", "", "", 0
        if i0 < 0:
            note = "before first file"
        else:
            i_shot = locate(t)
            sess = files[i_shot][1]
            fname = os.path.basename(files[i_shot][2])
            dur, frac, _, _ = header(files[i_shot][2])
            k = i0
            cover_end = None
            ok = True
            while k < len(files) and files[k][0] <= b:
                d_k, _, _, _ = header(files[k][2])
                if files[k][1] != sess:
                    ok, note = False, f"session changes inside the window ({files[k][1]})"
                    break
                if cover_end is not None and (files[k][0] - cover_end).total_seconds() > 0.5:
                    ok, note = False, f"gap {(files[k][0] - cover_end).total_seconds():.1f} s before {files[k][0]:%H:%M:%S}"
                    break
                if k == i0 and files[k][0] + dt.timedelta(seconds=d_k) < a:
                    ok, note = False, "window starts after the end of the previous file"
                    break
                cover_end = files[k][0] + dt.timedelta(seconds=d_k)
                nfile += 1
                k += 1
            if ok and (cover_end is None or cover_end < b):
                ok, note = False, "record ends before shot + post"
            covered = ok
        rows.append(dict(line=line, shot=r["shot"], shot_time_utc=t.strftime("%Y-%m-%d %H:%M:%S.%f"),
                         lat=f"{r['lat']:.6f}", lon=f"{r['lon']:.6f}", session=sess, file_with_shot=fname,
                         frac_us=frac, frac_s=(frac / 1e6 if isinstance(frac, int) and frac >= 0 else ""),
                         n_files=nfile, covered=int(bool(i0 >= 0 and not note)), note=note))

tagp = "-".join(args.lines) + (f"_{args.tag}" if args.tag else "")
fn = P.out(f"shot_session_map_v1_{tagp}_{stamp}.csv")
with open(fn, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"\n{'line':<8} {'session':<34} {'shots':>6} {'covered':>8}  offsets (s) seen   time span (UTC)")
grp = defaultdict(list)
for r in rows:
    grp[(r["line"], r["session"])].append(r)
for (line, sess), rr in sorted(grp.items()):
    fr = sorted({r["frac_s"] for r in rr if r["frac_s"] != ""})
    cov = sum(r["covered"] for r in rr)
    print(f"{line:<8} {sess or '(none)':<34} {len(rr):>6} {cov:>8}  {fr}   "
          f"{rr[0]['shot_time_utc'][:19]} .. {rr[-1]['shot_time_utc'][:19]}")
bad = [r for r in rows if not r["covered"]]
print(f"\nshots NOT fully recorded over [-{args.pre:g}, +{args.post:g}] s: {len(bad)} of {len(rows)}")
for r in bad[:40]:
    print(f"  {r['line']}/{r['shot']}  {r['shot_time_utc'][:19]}  {r['note']}")
if len(bad) > 40:
    print(f"  ... {len(bad) - 40} more in the CSV")
print(f"\nwrote {fn}")
