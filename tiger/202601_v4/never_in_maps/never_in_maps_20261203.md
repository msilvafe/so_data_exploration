# SAT detectors that never reach the maps (2026-12-03)

## Periods

| Platform | Period | Notes |
|---|---|---|
| satp1 | 2025-03-13 → 2026-11-30 | starts at the ISO-v4 paper list (`~/repos/iso-sat/v4_paper/preprocessing/satp1/listv4_paper.txt`) |
| satp3 | 2024-08-01 → 2026-11-30 | starts at the ISO-v4 paper list (`~/repos/iso-sat/v4_paper/preprocessing/satp3/listv4_paper.txt`) |
| satp2 | 2026-04-01 → 2026-11-30 | no paper list, so all of its 260702 data |

Each platform had the same 7 UFMs throughout its period.

## Definitions

- **Template:** every optical detector of the band in the focal plane of those UFMs.
- **Never loaded:** the detector is in the `dets` axis of no init-layer preprocessing group on any day of the period. That axis is what get_meta returns, and it matches `n_dets_loaded`.
- **Always cut:** loaded at least once, but never has detector-hours in the maps (K_CMB noise aggregation).

## Totals

| Platform | Band | Template | Never loaded | — no det_match assignment | — assigned, never loaded | Always cut | Kept at least once |
|---|---|---|---|---|---|---|---|
| satp1 | f090 | 6020 | 917 (15.2%) | 595 | 322 | 657 (10.9%) | 4446 |
| satp1 | f150 | 5892 | 978 (16.6%) | 797 | 181 | 323 (5.5%) | 4591 |
| satp2 | f220 | 6020 | 1151 (19.1%) | 769 | 382 | 97 (1.6%) | 4772 |
| satp2 | f280 | 5958 | 1326 (22.3%) | 931 | 395 | 135 (2.3%) | 4497 |
| satp3 | f090 | 5836 | 873 (15.0%) | 482 | 391 | 378 (6.5%) | 4585 |
| satp3 | f150 | 5894 | 819 (13.9%) | 417 | 402 | 332 (5.6%) | 4743 |

"No det_match assignment" means no readout channel maps to the detector in any det_match version, so it was never matched to a tuned resonator. "Assigned, never loaded" means it has an assignment but get_meta never returned it, for example because it has no det_cal or was not in the tune.

The always-cut detectors are cut in nearly every observation, not just a few. The median detector was loaded in 6034 / 4489 groups (satp1 f090 / f150), 2658 / 2710 (satp2) and 10571 / 9905 (satp3).

## Which step cuts the always-cut detectors

Each detector is counted under the step that removed it in most of its groups.

| Cut step | satp1 f090 | satp1 f150 | satp2 f220 | satp2 f280 | satp3 f090 | satp3 f150 |
|---|---|---|---|---|---|---|
| fp_flags / detcal_nan_cuts | 324 | 132 | 17 | 23 | 186 | 143 |
| ptp_flags | 230 | 89 | 20 | 40 | 52 | 40 |
| noise bounds / cut_bad_dist / relcal missing | 53 | 47 | 55 | 63 | 54 | 64 |
| proc layer (azss / noise fit / inv_var) | 32 | 41 | 0 | 0 | 86 | 84 |
| det_bias_flags | 4 | 7 | 3 | 7 | 0 | 1 |
| other (dark, trends, jumps, glitches, moon, noisy subscans) | 14 | 7 | 2 | 2 | 0 | 0 |
| **total** | 657 | 323 | 97 | 135 | 378 | 332 |

Two of these categories combine several cuts. I split them on a sample of 60 random groups per platform (`split_sample.py`), counting always-cut detector-groups:

| Platform | fp_flags (fp_nans) | detcal_nan_cuts | White noise > max | White noise < min | f_knee > 7 Hz | cut_bad_dist or relcal missing |
|---|---|---|---|---|---|---|
| satp1 | 1097 | 458 | 243 | 0 | 46 | 193 |
| satp2 | 0 | 154 | 188 | 0 | 81 | 33 |
| satp3 | 1056 | 125 | 55 | 6 | 59 | 518 |

## Where they are

These come from the maps in this directory. Per-UFM counts and top reasons are in `never_in_maps_per_ufm_reasons.csv`.

- **satp1 f090, ufm_mv18:** the top rows are always cut, mostly by `ptp_flags` (100 detectors).
- **satp1 f090, ufm_mv22:** the edge rows, by fp_flags / detcal_nan_cuts (178).
- **Never-loaded detectors:**
  - Detectors with no det_match assignment form diagonal stripes and blocks of rows. These look like bias lines or readout groups that are never tuned. Examples: satp1 mv19 / mv52r1 / mv51 f090, mv48r1 f150 (241), mv52r1 f150 (276).
  - On satp3, the detectors that are assigned but never loaded are concentrated in the outermost rows of the wafers.
- **satp3:** a larger share of always-cut detectors are cut in the proc layer (86 / 84).
- **satp2:** always-cut detectors are few (97 / 135) and scattered. There the losses are mainly never-loaded detectors: 19–22% of the template.

## Method and provenance

**How the cut step is found:**
- Every saved step of the init-layer archive keeps a per-detector `valid` flag (`<step>/valid`, RangesMatrix `ends`), marking the detectors alive when the step ran.
- A detector is cut by the select between the last saved step where it is alive and the next one.
- Detectors that survive the init layer but are missing from the aggregation were cut in the proc layer. If the whole group is missing, it counts as "group lost after init".
- Check: in six sample satp2 groups this reproduced the stats-DB `det_<N>_ndets` cascade exactly.

**Cross-check:** the always-cut set from the attribution counts is identical to the one from the loaded and detector-hours files on every platform-band (column `ac_both` in `never_in_maps_summary.csv`).

**Outputs used** (all in `/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/never_in_maps/` unless noted):

| What | Produced by | Run |
|---|---|---|
| `longterm/<p>/fp_loaded.npz` | `fp_loaded_build.py` | job 5272222 |
| `<p>_cut_attribution.npz` | `fp_cut_attribution.py` | job 5272419, 65 min; 94,913 satp1, 37,700 satp2 and 144,170 satp3 groups, 0 unreadable |
| reasons, summary and per-UFM CSVs | `summarize_never_in_maps.py` | — |
| plots | `fp_never_in_maps_plots.py` | — |

**Caveat:** "no det_match assignment" is tested against the union of all det_match versions on tiger, so it slightly undercounts detectors unassigned in the context's own version.
