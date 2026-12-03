# LAT full/v1: cuts-and-stats DB, wiki report and plotly dashboards (NERSC)

You are working in a clone of `so_data_exploration` on NERSC (Perlmutter). The goal is to do for **all LAT data
up to today, including the ISO period**, what was done on tiger for the 2025-only `lat_20261114` archive:

1. build a cuts-and-stats SQLite DB (plus the per-detector noise aggregation) from the collaboration's
   `full/v1` preprocessing archive;
2. analyse it and write a **wiki data-summary page** (Confluence-paste HTML, same structure as the
   `lat_20261114` page);
3. build **plotly HTML dashboards** (weekly and monthly "this interval vs history" reports) for the LAT, in
   the style of the SAT quality reports.

Work in phases and stop at each checkpoint (marked **ASK**) for my decision.

## Inputs

- Preprocessing archive (single layer, `preprocess_tod` style):
  - index `/global/cfs/cdirs/sobs/lat-iso/full/v1/preprocessing/archives/process_archive.sqlite`
  - data `/global/cfs/cdirs/sobs/lat-iso/full/v1/preprocessing/archives/preprocess_archive.h5`
  - plot_dir and any errlog are in the same `archives/` folder.
- Context: `/global/cfs/cdirs/sobs/lat-iso/full/v1/contexts/use_this_261119.yaml`.
- Preprocessing config: reproduced in the appendix (I pasted it). Find the YAML on disk under
  `/global/cfs/cdirs/sobs/lat-iso/full/v1/`, diff it against the appendix, and use the on-disk file as
  `--init-config`. If you can't find it, write the appendix to a file in your work area and say so.
- Reference material from tiger, which I'll copy to `$HOME/lat_ref_20261114/`:
  - the delivered data-summary and run pages (`CONFLUENCE_PASTE_lat_20261114_data_summary_delivered_v6.html`,
    `CONFLUENCE_PASTE_lat_20261114_run_delivered_v2.html`, `CONFLUENCE_DETAILS_section5_lat_20261114.html`);
  - `lat_summary.json`, the numbers that page was built from;
  - `figures/`, the page figures.
  If the folder isn't there, ask me rather than guessing the layout.
- An older copy of the SAT dashboards this should resemble is on NERSC:
  `/global/cfs/cdirs/sobs/www/users/msilvafe/sat_quality_reports/`. Use it only as a style reference.
  New reports are published only to my site public_html (see phase 4), never to the NERSC portal.

## Code in this repo

| File | Role | State |
|---|---|---|
| `track_cuts_and_stats_parallel.py` (+ `track_cuts_and_stats.py`) | stats DB + noise aggregation | LAT-ready. Single-layer archive: omit `--proc-config`. Use `--wafers-from-obsdb` (3 slots per tube) and `--aggregate-noise T`. Bands are looked up per obs. The six `source_flags.<planet>` labels sum into one `source_flags` column. |
| `tiger/202601_v4/lat_stats/run_lat_20261114_cuts_stats.slurm` | tiger job for the above | template for flags and options; paths and SBATCH lines are tiger-specific |
| `tiger/202601_v4/lat_stats/loaded_dets_lat.py` (+ `run_lat_20261114_loaded_dets.slurm`) | loaded-detector counts per group (yield denominator) | same |
| `tiger/202601_v4/lat_stats/lat_summary.py` | every number on the data-summary page → `lat_summary.json` | paths and the 2025 date range are hard-coded for tiger; parametrise them |
| `tiger/202601_v4/lat_stats/make_lat_20261114_figures.py`, `make_lat_20261114_section5_figures.py` | page figures | same |
| `generate_yield_and_efficiency_plots.py` | shared yield / efficiency / NET / depth functions (weekly series) | generic |
| `tiger/202601_v4/sat_quality_reports.py` + `sat_recent_vs_history.py` | SAT dashboards (`build` = long-term series, `render` = weekly/monthly `report.html` with plotly) | **SAT-specific**: `PLATFORMS`, `NDES=6020`, `FS=200`, `FP_META`, APEX PWV. Make a LAT version (per tube and band) rather than adding LAT branches throughout. |
| `tiger/202601_v4/apex_pwv_archive.py` | PWV per obs | check it can run from NERSC |
| `tiger/202601_v4/lat_stats/md_to_page.py`, `confluence_changes.py` | Markdown → Confluence-paste HTML; per-section change list between two pages | generic |

## Phases

### 1. Orient (login node, light reads only)

- Find the SO Python environment on NERSC (soconda module). Report the sotodlib version, and whether it has
  the flag-buffer fix described under "Known issues".
- Read the context. Check where obsdb, obsfiledb and the calibration metadata live and what time range each
  covers: det_cal, relcal, abscal, and whether the context has abscal at all.
- Count the observations in the archive and their time range.
- Compare with the CMB observations in obsdb up to 2026-11-30, by tube and month. Report what isn't
  processed; don't preprocess anything.
- Estimate the job size in groups (obs × wafer slots × bands).

**ASK:** send me a short orientation report with:
- the env, sotodlib version and fix status;
- archive coverage vs obsdb;
- a proposed output location (work in `$PSCRATCH`; keep final DBs and HTML somewhere persistent, e.g. under
  `/global/cfs/cdirs/sobs/users/` — let me pick);
- the SLURM account and QOS. The repo's older NERSC scripts used `--account=mp107b --constraint=cpu`;
  confirm that's still right;
- the planned node count and walltime, with the scaling you used. tiger: 93,458 groups took under 3 h on
  8 × 112 tasks.

### 2. Cuts-and-stats DB

- Write the NERSC SLURM scripts in `nersc/lat_full_v1/` (stats and loaded-dets), following
  `run_lat_20261114_cuts_stats.slurm`.
- Validate on a small sample first: about 20 observations spread over 2025 and 2026, MF and UHF. Run this
  in an interactive allocation or a small job, not on a login node. Check the step columns against the
  config's process_pipe.
- **ASK** before every `sbatch`: show me the script and the expected cost. Don't submit anything until I
  say yes.

### 3. Analysis and wiki page

- Adapt `lat_summary.py` and the figure scripts to this DB and the full time range. Keep the page's
  section structure; see `$HOME/lat_ref_20261114/` and the outline below.
- Write the page as Markdown and render it with `md_to_page.py`.
- Every number on the page has to trace back to a script and its output. Name the stats DB and the
  command in the page's sources section.
- If the conclusions say something new or surprising, get an independent review (a fresh subagent given
  the code and data, not your conclusions) before calling the page done.

### 4. Dashboards

- LAT version of `sat_quality_reports.py`: weekly (Sunday-to-Sunday UTC) and monthly windows. Each number
  is shown as: this interval | usual range (median and 5–95% of earlier windows) | expected at this PWV |
  status.
- Split by tube and band; the combined view is per band.
- Write the output to my work area first.
- **Publishing:** reports no longer go to the NERSC portal. They go only to my site public_html, at
  `site_login:/so/home/msilvafe/public_html/lat_quality_reports/` (the folder already exists).
  - I copy them there myself: it needs my password and TOTP.
  - When the pages are ready, give me the folder to copy and the `rsync` command.
  - **ASK** first: the pages are public, so check the content can be public.

### 5. Focal-plane detector maps page

This is the LAT version of the SAT focal-plane page. It has a drop-down per optics tube. For each tube it shows:
- weekly videos of where the detector-hours came from (kept detectors, and never-kept ones);
- maps of the detectors never loaded and the detectors always cut over the whole period;
- for the always-cut detectors, the cut step that removes them.

A 2025-only version from the tiger `lat_20261114` run already exists. This phase reruns it on full/v1.

**Prerequisite:** do this after phase 2. It needs the full/v1 stats DB and noise aggregation.

**Code** (all in this repo):
- `tiger/202601_v4/lat_stats/lat_fp_build.py` does the data step, which needs the archive.
  - It is standalone: it needs only h5py, numpy, pandas and pyyaml, and imports nothing else from the repo.
  - Every path and version comes from a YAML config.
  - Templates: `nersc/lat_full_v1/lat_fp_full_v1.yaml` (fill its TODOs) and `nersc/lat_full_v1/run_lat_fp_build.slurm`.
  - The tiger config `tiger/202601_v4/lat_stats/lat_fp_tiger_20261114.yaml` is a worked example.
- `tiger/202601_v4/lat_stats/lat_fp_site.py` renders the page (videos, plots, HTML) from the builder's output.

**How the builder works:**
- **Loaded:** a detector is loaded in a group if it is in that group's `dets` axis in the archive.
- **Cut step:** every saved step's `valid` RangesMatrix marks the detectors alive when the step ran. A detector is cut by the
  select between the last saved step where it is alive and the next one.
- **Kept:** survivors are the detectors in the noise aggregation. Detector-hours use obsdb durations; observing seconds per
  day come from the stats DB.
- **Output:** one `<tube>_fp.npz` per tube, about 0.4 MB each. Tubes are found from the obs_ids, so ASO tubes are picked up
  automatically.

**Steps**

1. **Fill the config.**
   - Take `obsdb`, `manifests`, and the `det_match` and `focal_plane` versions from the context's metadata list.
   - Take `aggregation`, `stats_db` and `out` from your phase-2 outputs.
   - Check that `focal_plane.h5` in that version has time-keyed top-level entries with `<tube>/<ufm>/focal_plane`
     datasets. Tiger's `lat_focal_plane_250810r6` does, plus a `fake` entry that is skipped. If the layout differs,
     adapt `positions()` and say so.
2. **Check the step list.** Run on a login node (light reads):
   `python3 lat_fp_build.py --config <cfg> --check-steps 20`.
   - For each sample group it prints the alive count per configured step, the stats-DB cascade and the final count.
   - **Pass:** "0 of 20 sample groups disagree".
   - "saved steps not in config: ['acu_drops', 'smurfgaps']" is expected. Those steps have no select.
   - Any other unlisted saved step, a non-monotonic sequence, or a final count different from the stats DB means
     `steps` / `cut_after` don't match this config or sotodlib version. Fix them before the build.
   - On tiger, `valid` of step k equals the stats-DB `det_<k-1>` count, i.e. the detectors entering step k.
3. **Run the build as a job.**
   - **ASK** before `sbatch`: fill `run_lat_fp_build.slurm` with the account, QOS and environment from phase 1, and show it
     to me.
   - Scale: tiger did 75,493 groups in 4 min on 32 CPUs, with 5.8 GB max RSS.
4. **Sanity checks.** Report these with the numbers:
   - 0 unreadable groups.
   - For each band, the summed `kept` column of `<band>_counts` over the tubes equals the number of entries in
     `noise_aggregation_<band>.h5` (`det_ids` length). On tiger they were equal in all four bands.
   - `other` and `group lost after preprocessing` are near 0.
   - The count of "loaded labels off the template". Those are detectors with no focal-plane position, and they are exactly
     the ones `fp_flags` cuts. They can't be drawn, and the page footer says so.
5. **Hand the output back.** Default: copy the `<tube>_fp.npz` files (a few MB) somewhere I can reach, and tell me where. I'll
   bring them to tiger and render the page there with `lat_fp_site.py --config <tiger copy of the config> --fp-dir <dir>`.
   Tiger has a working ffmpeg (MP4 + VP9 WebM) and the APEX PWV archive.
   - Render at NERSC instead only if both of these hold:
     - `ffmpeg -encoders` lists `mpeg4` and `libvpx-vp9`;
     - the repo's SAT modules import there (`sat_quality_reports`, `fp_dethours_gif`, `fp_never_in_maps_plots`,
       `fp_site_build`).
   - Set the `site:` block when rendering at NERSC. For PWV, find the SO APEX PWV h5 archive on NERSC
     (`apex_pwv_*.h5`, written by `sotodlib.io.ancil`). Never query ESO.
6. **Publishing.** The page goes to `site_login:/so/home/msilvafe/public_html/lat_focal_plane_maps/`. I copy it myself.
   **ASK** before saying it is ready.

## Definitions to keep (from the `lat_20261114` page)

- An LAT obs_id is one optics tube. A **scan** is the set of tube-obs whose start times fall within 5 min
  of each other; it plays the role of the SAT's observation.
- **Designed detectors:** 860 per UFM. MF had 12 UFMs (10,320 per band) and UHF 6 (5,160) in 2025.
  **Check 2026**: tubes and UFMs may have changed with ASO. Take the populated tubes and wafer slots from
  obsdb by date; don't hard-code them.
- **NET** is T only, from the per-group `noise_T_white_noise_q50` / √2 (not the SAT's /2).
- **Map depth** uses f_sky = 0.4 and observing efficiency 0.2.
- **Units.** This config calibrates to pW and applies relcal; the abscal step is commented out, so noise
  is in relcal-pW, not K_CMB. For NET in µK√s, apply abscal per observation from the context's abscal
  product (`abscal_lookup.py` shows the pattern). Say which abscal you used.
- **NET benchmarks.** The LAT team uses v3r7 per-detector NET: 314.7 / 404.5 / 918.6 / 2077.1 µK√s for
  f090 / f150 / f220 / f280 (LAT Commissioning Review, slide 19). The `lat_20261114` page used V3r6
  (`lat_summary.py` `NET_BENCH`). Use v3r7 and cite it.
- **Sample flag fraction** = flagged ÷ `total_samples`: `total_samples` already includes the flagged
  samples. The old page's flagged ÷ (flagged + total) was wrong (8.22% vs 7.60% in Sep 2025), and its
  mapping efficiency did not remove flagged samples. Fix both here.

## Eras and phases (provenance: M. McCrackan on Slack, 2026-11-14, and obsdb tags)

- Before June 2025: commissioning. ISO starts June 2025.
- Relcal gap 2025-06-30 to 08-19 (snowstorm around Aug 1). Mirror alignment around Aug 28, so the abscal
  gap runs 08-19 to 09-01. The best data are from 2025-09-01 (abscal segment `alignment2`).
- ISO phases from obsdb tags: deep56 07-24 to 10-10; type1/type2/phase1 scan tests 10-10 to 10-29; type3
  wide field 10-09 to 12-12.
- ASO CMB from 2026-04-26 14:30 UTC: mostly type1 wide field, plus `galactic_center` and `bossn`. The GC
  tag is `GalacticCenter` in 2025 and `galactic_center` in ASO.

Report the page by era (commissioning / ISO pre-alignment / ISO post-alignment / ASO) as well as by month.

## Known issues to check, not rediscover

- **Flag-buffer bug.** `AcuDropFlags.calc_and_save` and `expand_smurfgaps_flags` build a RangesMatrix
  whose rows are one shared `Ranges`, then call `.buffer(200)`. The shared object gets buffered n_dets
  times, so each flag is gap ± 200·n_dets samples. The fix is `.buffered()`. It was unfixed on sotodlib
  master as of 2026-11-13; my fix was on a local tiger branch. This config buffers both flags by 200.
  - Test which sotodlib built the archive: in a few groups with acu_drops or smurfgaps flags, check
    whether the flag width is the gap ± 200 or ± 200·n_dets.
  - If it's the bug, don't quote those flag fractions as data quality. Say so on the page.
  - acu_drops flags appear only from 2025-11-25, when the site bookbinder got sotodlib PR 1457. Earlier
    books have no flag fields and read as zero drops.
- **Attrition.** Count losses from the expected groups in obsdb (`wafer_slots_list` × bands), not from
  `success=0` rows. On the SATs the stats DB has placeholder rows for absent wafers; check whether the LAT
  DB does too.
- **Calibration gaps** set most archive losses in 2025: abscal starts 2025-04-17 with gaps 06-08 to 06-11
  and 08-19 to 09-01; the relcal gap is 06-30 to 08-19; relcal `missing_factor` removed about 40% of
  Apr–Jun groups. Check what `use_this_261119` changed here.
- **i4 ws0 = ufm_mv14.** White noise 2–10× higher (in pW too) from an mv14-only retune on 2025-10-22
  18:19 UTC. From 10-30 its det_match has no SMuRF bands 0–3. Cause open. See whether it persists in
  2026.
- **No noise cut.** The noise step here only measures (its `select` is commented out), so unlike
  `lat_20261114` there is no min/max noise cut. The old f090 "noise-floor" issue (section 5.5) doesn't
  apply.
- **Reloading TODs** (only if needed): obsfiledb paths may be relative, so check `ctx.obsfiledb.prefix`.
  Under srun, importing `sotodlib.preprocess` can call MPI_Init. In non-MPI drivers set
  `DISABLE_MPI=true`.

## Page outline (`lat_20261114` data summary, keep this structure)

1. Summary (1.1 dataset coverage, 1.2 top-level statistics)
2. Ratio metrics (2.1 attrition at observation and group level, 2.2 detector cuts, 2.3 sample flags,
   2.4 efficiency)
3. Noise, array NET and map depth (3.1 definitions, 3.2 per-detector NET, 3.3 array NET, 3.4 map depth,
   3.5 comparison with the Commissioning Review)
4. Metadata and context
5. Anomalies and their causes
6. Stats DB file paths

Also produce a short "run" page: data selection, context, config, how it was run, what reached the
archive, where the files live.

## Rules

- **Compute.** No analysis on login nodes; use sbatch or salloc. Ask before any `sbatch`, since it spends
  my allocation. Reading `squeue`/`sacct`/logs is fine.
- **Files.** Work files go in `$PSCRATCH` (or the agreed CFS folder), never `/tmp`. Don't write into
  shared collaboration folders (`/global/cfs/cdirs/sobs/lat-iso/...`).
- **Numbers.** Show the numbers and the command that produced them. When citing a benchmark or external
  figure, give its source.
- **Git.**
  - Commit only when I ask: no Claude or AI attribution lines in commit messages, and don't push without
    asking.
  - `.gitignore` keeps the repo to code (CONFLUENCE_*, PNG, PDF and logs are ignored), so keep outputs
    outside the repo.
- **Subagents** don't see this prompt; repeat the compute, files and numbers rules to them.
- Don't guess paths, accounts or metadata versions. If something isn't where this prompt says, report
  it and ask.

## Appendix: the preprocessing config I was given

```yaml
context_file: "/global/cfs/cdirs/sobs/lat-iso/full/v1/contexts/use_this_261119.yaml"
plot_dir: "/global/cfs/cdirs/sobs/lat-iso/full/v1/preprocessing/archives/"

subobs:
  use: ["wafer_slot", "wafer.bandpass"]
  label: wafer_slot

archive:
  batch_size: 100
  index: "/global/cfs/cdirs/sobs/lat-iso/full/v1/preprocessing/archives/process_archive.sqlite"
  policy:
    type: "simple"
    filename: "/global/cfs/cdirs/sobs/lat-iso/full/v1/preprocessing/archives/preprocess_archive.h5"

process_pipe:
    - name: "pointing_model"
      process: True

    - name: "correct_iir_params"
      process:
          ignore_time: True # added to prevent failures
          check_srate: 1.0 # make sure we don't run with wrong parameters

    - name: "smurfgaps_flags"
      calc:
        buffer: 200
        name: "smurfgaps"
        merge: True
      save: True

    - name: "acu_drop_flags"
      calc:
        buffer: 200
        name: "acu_drop_flags"
        merge: True
      save: True

    - name : "fp_flags"
      calc:
        merge: False
      save: True
      select: True

    - name: "detcal_nan_cuts"
      calc:
        fields: ["tau_eff", "phase_to_pW"]
      save: True
      select: True

    - name: "flag_turnarounds"
      process:
        method: "scanspeed"
      calc:
        method: "scanspeed"
      save: True

    - name: "det_bias_flags"
      calc:
        rfrac_range: [0.2, 0.8]
      save: True
      select: True

    - name: "detrend"
      process:
        method: "linear"

    - name: "trends"
      calc:
        max_trend: 2.5
        t_piece: 10
      save: True
      select:
        kind: "any"

    - name : "source_flags"
      calc:
        mask: {"shape": "circle",
               "xyr": [0.0, 0.0, 0.167]} # degrees
        center_on: ["venus", "mars", "jupiter", "saturn", "uranus", "neptune"]
        res: 1.0 # arcmin
        max_pix: 528768000 # max number of allowed pixels in map
        distance: 0.167 # max distance of footprint from source in degrees
      save: True
      select: True # optional

    - name: "glitchfill"
      flags: "source_flags.venus"
      process:
        nbuf: 100
        use_pca: False
        modes: 1
        wrap: "signal"
        in_place: True

    - name: "glitchfill"
      flags: "source_flags.mars"
      process:
        nbuf: 100
        use_pca: False
        modes: 1
        wrap: "signal"
        in_place: True

    - name: "glitchfill"
      flags: "source_flags.jupiter"
      process:
        nbuf: 100
        use_pca: False
        modes: 1
        wrap: "signal"
        in_place: True

    - name: "glitchfill"
      flags: "source_flags.saturn"
      process:
        nbuf: 100
        use_pca: False
        modes: 1
        wrap: "signal"
        in_place: True

    - name: "glitchfill"
      flags: "source_flags.uranus"
      process:
        nbuf: 100
        use_pca: False
        modes: 1
        wrap: "signal"
        in_place: True

    - name: "glitchfill"
      flags: "source_flags.neptune"
      process:
        nbuf: 100
        use_pca: False
        modes: 1
        wrap: "signal"
        in_place: True

    - name: "jumps"
      calc:
        function: "twopi_jumps"
      save:
        jumps_name: "jumps_2pi"
      select:
        max_n_jumps: 10

    - name: "fix_jumps"
      process:
        jumps_aman: "jumps_2pi"

    - name: "glitchfill"
      flags: "jumps_2pi.jump_flag"
      process:
        nbuf: 100
        use_pca: False
        modes: 1
        wrap: "signal"
        in_place: True

    - name: "jumps"
      calc:
        function: "slow_jumps"
      save:
        jumps_name: "jumps_slow"
      select:
        max_n_jumps: 10

    - name: "fix_jumps"
      process:
        jumps_aman: "jumps_slow"

    - name: "glitchfill"
      flags: "jumps_slow.jump_flag"
      process:
        nbuf: 100
        use_pca: False
        modes: 1
        wrap: "signal"
        in_place: True

    - name: "glitches"
      calc:
        t_glitch: 0.007
        buffer: 100
        hp_fc: 6
        n_sig: 15
      save: True
      select:
        max_n_glitch: 200
        sig_glitch: 15
        max_t_frac: 0.01

    - name: "glitchfill"
      flags: "glitches.glitch_flags"
      process:
        nbuf: 100
        use_pca: False
        modes: 1
        wrap: "signal"
        in_place: True

    - name : "combine_flags"
      process:
        flag_labels: ["jumps_2pi.jump_flag", "jumps_slow.jump_flag",
                      "glitches.glitch_flags", "source_flags.venus",
                      "source_flags.mars", "source_flags.jupiter",
                      "source_flags.saturn", "source_flags.uranus",
                      "source_flags.neptune","turnaround_flags.turnarounds",
                      "smurfgaps.smurfgaps", "acu_drops.acu_drop_flags"]
        total_flags_label: "glitch_flags"
        method: "union"

    - name: "calibrate"
      process:
        kind: "array"
        cal_array: "det_cal.phase_to_pW"

    - name: "fourier_filter"
      process:
        filters:
          - name: "iir_filter"
            filter_params:
              invert: True
          - name: "timeconst_filter"
            filter_params:
              timeconst: "det_cal.tau_eff"
              invert: True

    - name: "detrend"
      process:
        method: "linear"

    - name: "apodize"
      process:
        apodize_samps: 2000

    # - name: "calibrate"
    #   process:
    #     kind: "array"
    #     cal_array: "abscal.abscal_cmb"

    - name: "calibrate"
      skip_on_sim: True
      process:
        kind: "array"
        cal_array: "relcal.rel_factor"
      select:
        cut_array: "relcal.missing_factor"

    - name: "psd"
      signal: "signal"
      wrap: "psdT"
      process:
        freq_spacing: .05
        average: "median"
        noverlap: 0
        full_output: True
      save: True

    - name: "noise"
      fit: False
      subscan: False
      psd: "psdT"
      calc:
        low_f: 10
        high_f: 20
        merge_name: "noise_statsT"
      save:
        wrap_name: "noiseT"
      # select: (commented out in the original: min/max noise per band in K_cmb/sqrt(Hz))

    # tod_stats and noisy_subscan_flags steps are commented out in the original.
```
