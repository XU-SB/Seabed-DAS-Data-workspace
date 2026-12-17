# Muroto DAS Study 2 — Stage 1 report: cable geometry and clock

Version v1, 2026-12-17. Closes Stage 1 of Study 2 (air-gun travel-time tomography for an FWI
starting Vp model). This document stands alone; it supersedes the running log
`Study2_stage_log_20261216.md` (kept unchanged) as the reference for Stage 1.

Authority for constants and conventions: rev4 (20261211), `muroto_paths` v3. All numbers below
come from runs on the real data (workstation ETEC-WSL01 for extraction; analysis reproduced from
the returned files). File names, versions and md5 sums are in §9.

---

## 0. Bottom line

| Item | Result | Confidence / limits |
|---|---|---|
| SEG-Y time base | Bytes 169–172 = sub-second start of each file (µs), constant per recording session, multiple of 2 ms. True file start = header integer second + fraction. Times from the integer second are early by the fraction (Active3: 0.464 s). | Established (12 sessions, all multiples of 2000 µs; Active2 change coincides with a recording restart). |
| Shot → session map | 1330 shots, 1328 covered. MROBS02: all 662 in Active3 (0.464 s). MROBS01: Active1 160 (0.336 s), Active2 311 (0.228/0.46/0.59/0.71 s), Active3 197 (0.464 s). Not covered: MROBS01/1205, 1207. | Complete. |
| Cable position offset s (channel at observed fibre f sits at table row f + s) | s ≈ 1.76 km adopted (local values 1.65–1.86 km over 15–24 km). s = 0 excluded. | Validated over ~15–26 km; not tested by water waves at 0–14 km and 26–50 km. |
| (a) fibre shift vs (b) route error at the 18.10 km table bend | (b) rejected (no kink at 18.10 on observed fibre: 5 reject, 3 inconclusive, 0 support). | 16.40 km: no sharp kink observed either (bend deflection only 1.6°). The relocation (below) is consistent with (a). |
| Per-channel relocation (water wave, both lines) | Resolved and adopted over observed fibre **16.76–21.02 km**: corrections to the table position at f + 1.76 are du −108…+104 m (along route), dv −145…+65 m (lateral), dz −27…+203 m (down). Per-channel σ 21–61 m; differential-time rms 4–6 ms. | Outside 16.76–21.02 km the geometry is the table at f + 1.76 (no water-wave constraint). 17.2–17.8 km correction (dz up to +200 m) coincides with the known disturbed fibre zone: treat as less reliable. |
| Water velocity (straight-ray, mean) | 1.48 km/s gives the lowest misfit (scan 1.46–1.54). | Weakly constrained (rms 5.70 vs 6.11 ms at 1.50). |
| Clock after the fraction correction | Near-apex absolute first-energy times agree with R/vw to within a few tens of ms; line difference reduced from −73 ms (table) to −38 ms (adopted geometry). | Absolute picks are limited by the primary/bubble ambiguity (MAD 63–74 ms). Valid for Active3 only (all 251 relocation shots are Active3). |

**Stage 1 is closed.** Geometry for Stage 2: `cable_geometry_s1g_v1_<stamp>.csv` (adopted column)
and the per-shot fraction from the session map. Open items for later stages are in §7.

---

## 1. Data and conventions

- DAS: Muroto seafloor cable (OptaSense), 4997 channels, 10 m pitch, gauge 104 ± 3 m, observed
  fibre 0.03–49.99 km; raw data read-only under `/home/kimurat/share/DAS_Muroto_1912_OptaSense`.
- Geometry table `muroto_das_channel_geometry.csv` (fibre_km, lat, lon, depth_m); bends at table
  rows 10.39 km (148.55°), 18.10 km (178.40°), 36.86 km, 44.37 km.
- Sources: air-gun lines MROBS01 (668 shots, 3 black-listed) and MROBS02 (662 shots); shot spacing
  200 m; both lines bearing 151.44° (parallel). The cable segment south of the 18.10 table bend runs
  roughly N–S, so the lines cross it at ~27°: MROBS02 crosses near observed fibre 16–17 km, MROBS01
  near 21.5–22 km (Fig. 4).
- Convention: the channel at observed fibre f sits at table row f + s (confirmed in the v5 code;
  the handover formula x(f − s) was a documentation error).
- Gathers: `clean_gather_v8` (cache tag g12, despike off), exported by `s1c_export_excerpt_v2`
  (2–40 Hz, 125 Hz, float16, −1…+10 s, ±8 km of fibre around the foot of the perpendicular).

## 2. Clock: SEG-Y bytes 169–172 and the shot → session map

`s0e_segy_subsecond_sessions_v1.py` read bytes 169–172 (uint32) across all sessions:

| session | value (µs) | span (2019 UTC) |
|---|---|---|
| InitDataCollection | 680000 | 11-30 06:01–07:00 |
| AmbientRecording3 | 408000 | 12-01 00:27–07:10 |
| ActiveRecording1 | 336000 | 12-01 07:14–23:04 |
| AmbientRecording4 | 956000 | 12-01 23:09–12-02 07:30 |
| ActiveRecording2 | 228000 → 590000 | 12-02 07:33–12-03 00:38 (restart between 10:58:24 and 14:24:25) |
| ActiveRecording3 | 464000 | 12-03 00:55–12-04 02:51 |
| ActiveRecording4 (20 m GL) | 50000 | 12-04 03:00–03:18 |
| ActiveRecording5 (20 m GL) | 16000 | 12-04 03:19–04:56 |
| ActiveRecording6 | 502000 | 12-04 05:06–23:59 |
| ActiveRecording7 | 314000 | 12-05 00:07–00:34 |
| ActiveRecording8 | 468000 | 12-05 00:38–03:10 |

Evidence that this is the file start fraction: one value per session, constant within a session,
the only change coinciding with a 1 s shift of the 15 s file grid (restart), and all values exact
multiples of the 2 ms sample interval.

`s0f_shot_session_map_v1.py` mapped every shot to its file and fraction
(`shot_session_map_v1_MROBS01-MROBS02_main_20261216_1725.csv`): 1330 shots, 1328 covered; per-shot
fractions for MROBS01 in Active2 are 0.228/0.46/0.59/0.71 s (file-level values).

Rule for all later work: **absolute time = clean_gather_v8 time + frac_s of the shot's file.**

## 3. Cable position offset s (rounds 1–3)

1. **Kink test** (`s1c_kink_test_v9.py`, MROBS01 1690–1700, pre-registered rule): a route error at
   the 18.10 km bend (hypothesis b) would put a slope kink at observed 18.10 km; a fibre shift
   (hypothesis a) puts it at 16.40 km. Result: (b) 5 reject, 3 inconclusive, 0 support; no sharp
   kink at 16.40 either. Controls: s = 0 and s = 1.70 geometries. Reproduced bit-for-bit on the
   workstation (summary md5 a7d7805fc534b3e45b612c4830f8ef44).
2. **Slope-profile fit** (clock-independent): MROBS01 left/right wing medians s = 1.86 / 1.76 km;
   MROBS02 1691–1696 right 1.51, left 2.23 (left weakly constrained). s = 0 excluded.
3. **Directivity**: s = 1.70 preferred over s = 0 in 11/11 MROBS01 shots.
4. **Semblance over s with a per-shot constant** (49 shots, both lines; τ restricted to exclude
   later phases): for shots with D ≤ 2.8 km, s = 1.73–1.80 km at 15–18 km and 1.70–1.72 km at
   19–24 km; MROBS01 and MROBS02 agree within 0.01–0.04 km (one outlier, MROBS01/1652 = 1.38).
   For D > 3 km, s trades off with the constant (0.7–2.2 km, unusable).

s = 1.76 km is adopted as the reference.

## 4. Water-wave data of round 4 (all shots within 10 km)

`s1d_select_geometry_shots_v2.py --all --dmax 10` → 251 shots (MROBS01 134 = shots 1567–1700,
MROBS02 117 = shots 1584–1700), all in Active3 (frac 0.464 s). Exported 251, failed 0.
`s1e_reduce_waterwave_v1.py`: per trace a 2.5 s window (−1.0…+1.5 s around R(f + 1.76)/1.48 − frac),
2–20 Hz, 62.5 Hz, traces with D ≤ 10 km → 194 794 (MROBS01) + 166 412 (MROBS02) traces.
Validated on the 49 round-3 excerpts against the original samples (relative error 2e-4, same
timing). `s1f_plot_waterwave_qc_v1.py`: gather mosaics (Fig. 1) and envelope-lag QC (Fig. 3).

### What the QC shows (why absolute picks fail)

- In the gathers the direct water wave follows R(f + 1.76)/1.48 − frac everywhere (Fig. 1): no gross
  geometry or clock error.
- The arrival is a multi-cycle train: a weak high-frequency onset (air-gun primary) followed
  0.1–0.2 s later by stronger low-frequency energy (bubble). Envelope cross-correlation, threshold and
  AIC picks jump between the two, and which one they lock onto depends on the shot–channel distance
  (Fig. 2: picks near the apex scatter by 0.1–0.3 s while the coherent arrival is smooth).
- Beyond ~3 km horizontal distance an earlier arrival appears whose lead grows with distance (Fig. 3,
  negative branch to −0.2 s at D ≈ 4–8 km). This is consistent with a seafloor/sediment-refracted
  wave overtaking the direct wave (for a 1 km water column and a sediment velocity of ~1.7 km/s the
  crossover is near 3 km). A later positive branch at D ≈ 6–10 km is a later phase.
- Absolute envelope picks with D ≤ 2.5 km gave 50–80 ms rms and drove a joint inversion to
  vw ≈ 1.6 km/s (unphysical). Absolute picks were therefore not used for relocation.

## 5. Per-channel relocation from differential times

Script `s1g_relocate_waterwave_v1.py` (reads only the two `ww_reduced_v1_*.npz`).

**Observable.** Consecutive shots of one line (200 m apart) recorded on the same channel have almost
the same waveform. Their arrival-time difference is measured by normalised waveform cross-correlation
(2–20 Hz, window −0.35…+0.45 s around the predicted time, lag ±60 ms, parabolic sub-sample,
cc ≥ 0.7). The phase definition, the source delay and the absolute clock cancel. Traces with
horizontal distance ≤ 2.5 km only (direct wave is the first arrival).
Result: 12 145 (MROBS01) + 8 780 (MROBS02) differences, median cc 0.90 / 0.89.

**Model.** For each channel, unknowns du (along the table route), dv (to the right of the route
direction), dz (down) relative to the table position at row f + 1.76; straight rays at a constant
water velocity vw; dt = (|p − S₂| − |p − S₁|)/vw. Gauss–Newton, weak priors (1.0, 1.0, 0.5 km),
3σ (MAD) rejection, pick σ 4 ms. One line constrains the along-line position and the range
√(lateral² + depth²); the second line, at a different lateral offset, separates lateral and depth.

**Results (vw = 1.48 km/s).** 1097 channels have ≥ 6 differences; 404 are resolved (both lines
≥ 5 differences, every σ < 80 m), between 16.07 and 21.52 km. Medians per km (resolved):

| observed fibre km | n | du (m) | dv (m) | dz (m) | σ du/dv/dz (m) | rms (ms) |
|---|---|---|---|---|---|---|
| 16–17 | 26 | +39 | +73 | +99 | 36/61/48 | 5.6 |
| 17–18 | 95 | −69 | −80 | +163 | 34/57/33 | 5.2 |
| 18–19 | 100 | +31 | −22 | +24 | 21/29/31 | 4.1 |
| 19–20 | 100 | +60 | −46 | +13 | 21/31/32 | 4.7 |
| 20–21 | 73 | +96 | −37 | +35 | 37/53/40 | 4.6 |
| 21–22 | 10 | +17 | −126 | +54 | 44/76/47 | 6.6 |

du is an along-route shift, so the local cable offset is s_local ≈ 1.76 + du ≈ 1.65–1.86 km, the same
range as the semblance and slope-fit estimates of §3.

**Checks.**

| check | result |
|---|---|
| MROBS01-only vs MROBS02-only along-route shift (lateral/depth pinned) | 472 channels; median difference −40 m, MAD 74 m |
| even vs odd shot pairs (joint) | du +2 m (MAD 91), dv +11 m (MAD 83), dz +5 m (MAD 100); single channels before smoothing |
| water-velocity scan 1.46/1.48/1.50/1.52/1.54 | rms 5.90/5.70/6.11/6.63/6.49 ms → 1.48 |
| absolute near-apex times (first energy, D ≤ 1 km) | residual MROBS01 −18 → −34 ms, MROBS02 +55 → +3 ms (table → adopted); line difference −73 → −38 ms |

The absolute check is independent of the relocation data (absolute vs differential times) and moves in
the right direction (the two lines come closer), but its picks are noisy (MAD 63–74 ms, primary/bubble
ambiguity), so it is supporting evidence only.

**Adopted geometry.** Running median over ±0.26 km of the resolved channels; adopted span = longest
stretch where ≥ 50 % of channels are resolved = **16.76–21.02 km**; outside it the edge correction is
tapered to zero over 0.5 km. Corrections in the span: du −108…+104 m, dv −145…+65 m, dz −27…+203 m.
Channel count: 427 relocated, 98 taper, 4296 table, 176 beyond the table end (observed fibre > 48.23 km
maps past the last table row; clamped to it).

The largest correction (17.2–17.8 km: du ≈ −100 m, dv ≈ −150 m, dz ≈ +200 m) lies in the fibre
zone (16.5–17.5 km) already known for weak, disturbed recordings. It is formally resolved (σ 33–57 m)
but may contain systematic error from poor coupling; Stage 2 should test the sensitivity of travel
times to using the table position there.

## 6. What Stage 1 delivers to Stage 2

1. `cable_geometry_s1g_v1_<stamp>.csv`: per channel fibre_km, table_row_km, table lat/lon/depth,
   du/dv/dz, adopted lat/lon/depth_m, flag (relocated / taper / table / beyond_table).
2. Per-shot fraction from the session map: add frac_s to every time from clean_gather_v8.
3. Water velocity 1.48 km/s (straight-ray mean) for water-path corrections.
4. Position uncertainty for travel-time error budgets: relocated span ±30–60 m per component
   (smoothed); table span: s uncertainty ±0.1 km along route and unknown lateral/depth error.
5. Pick definition warning: the direct wave is primary + bubble; first-arrival picks on DAS must state
   which feature they pick, and the same must be used for every shot (a 0.1–0.2 s difference).

## 7. Open items (not blocking Stage 2)

- Geometry at observed fibre 0–16 km and 21–50 km is not constrained by direct water waves (no shot
  of MROBS01/MROBS02 within ~2.5 km). The 44.37 km bend is untestable with these lines.
- The fraction correction is verified on Active3 only; Active1/2 shots of MROBS01 are all > 10 km
  from the cable. Their fractions come from the same header field and are applied the same way.
- Polarity: MROBS01 and MROBS02 reference wavelets correlate −0.80 (opposite polarity). Differential
  times within a line are unaffected; any cross-line waveform comparison must account for it.
- Absolute source delay (primary vs bubble) is not measured; it is absorbed in any constant fitted per
  line or per session.
- Straight-ray constant-velocity water model; ray bending in the real sound-speed profile is not
  modelled (effect absorbed in vw and dz).

## 8. Round history (short)

| round | content | outcome |
|---|---|---|
| R1 | kink tests v6–v8 (void: wrong phase), SEG-Y bytes 169–172 | clock fraction established |
| R1-5/6 | excerpts, kink test v9 developed on real data, WS reproduction | (b) rejected; s ≈ 1.76–1.86 |
| R2 | shot → session map, MROBS02 excerpts | all MROBS02 in Active3; MROBS02 s ≈ 1.5–2.2 |
| R3 | 49 geometry shots along the cable | semblance s 1.70–1.80 (D ≤ 2.8 km); c varies with position |
| R4 | all 251 shots within 10 km; reduce; QC; relocation | adopted geometry 16.76–21.02 km |

The position-dependent per-shot constant c seen in R3 (−0.31 → −0.44 s from 15 to 24 km, identical
for both lines) is explained by table depth/position errors of order 100–200 m, consistent with the
relocation corrections of §5.

## 9. Reproduction

Workstation layout `~/Base/JAMSTEC/muroto/study2_tomo/{code,out,fig,keep,send}`.

| step | program | output |
|---|---|---|
| clock | `s0e_segy_subsecond_sessions_v1.py` | session fractions |
| session map | `s0f_shot_session_map_v1.py` | `shot_session_map_v1_MROBS01-MROBS02_main_20261216_1725.csv` |
| kink test | `s1c_kink_test_v9.py` (+ `s1c_export_excerpt_v2.py`) | R1-6 results |
| round 4 | `run_round4_wall_v1.sh` → `s1d_select_geometry_shots_v2.py`, `clean_gather_v8.py`, `s1c_export_excerpt_v2.py`, `s1e_reduce_waterwave_v1.py`, `s1f_plot_waterwave_qc_v1.py`, `pack_round_v1.sh` | `keep/R4-1_wall_20261216_1930/` |
| relocation | `s1g_relocate_waterwave_v1.py` | `cable_geometry_s1g_v1_*.csv`, `reloc_channels_s1g_v1_*.csv`, `reloc_s1g_v1_*.npz/.log`, 3 figures |

Inputs of the relocation (md5): `ww_reduced_v1_MROBS01_20261216_1928.npz` b0631767184ed02977c6f836e65ac39e,
`ww_reduced_v1_MROBS02_20261216_1928.npz` 7032a42a9e7fc22c3fca60dfd7cdc484. The relocation is
deterministic; the numbers in §5 must be reproduced exactly from these inputs.

## Figures

1. `fig1_gathers_MR02.png` — MROBS02 gather mosaic (page 2/3), red = R(f + 1.76)/1.48 − frac, nothing fitted.
2. `fig2_apex_envelope_picks.png` — near-apex gathers aligned on the prediction, with envelope-cc picks
   (development diagnostic): picks jump between primary and bubble.
3. `fig3_lagqc_D.png` — envelope lag along the fibre, coloured by horizontal distance.
4. `fig4_reloc_map.png` — map: table route, shots, adopted positions, relocated span.
5. `fig5_reloc_profile.png` — du, dv, dz per channel with σ, adopted correction, coverage.
6. `fig6_reloc_checks.png` — line split, even/odd, vw scan, absolute times.
