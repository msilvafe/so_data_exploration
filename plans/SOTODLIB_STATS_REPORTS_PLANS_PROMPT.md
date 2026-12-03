# Brief: plans for generic sotodlib cuts/stats and quality-report scripts (tiger session)

## Background

I've built cuts/stats databases and SAT/LAT weekly/monthly quality reports as ad hoc scripts in this repo:
- on tiger: SAT, and the LAT `lat_20261114` run;
- on NERSC: LAT full/v1, the `lat_20261130` run.

The NERSC session did four things: ported the SAT report format to the LAT, added APEX PWV handling, made the cuts/stats
jobs chunked and resumable, and wrote the focal-plane map config.

I now want all of this turned into generic, config-driven sotodlib scripts, in `site_pipeline` or `preprocess`. They should:
- follow `site_pipeline` conventions and both my coding style and Michael McCrackan's;
- hard-code nothing per platform.

This session only brainstorms plans; I'll choose one.

## Task

Write **2–4 alternative plans** (no implementation yet). Each plan turns two things into sotodlib scripts that work for
any platform (LAT, SAT-P1/P2/P3, future ones):
- the cuts_and_stats generation;
- the analysis that feeds the weekly/monthly quality reports.

The scripts most likely belong in `sotodlib/site_pipeline` or `sotodlib/preprocess`.

## First, gather context (read before designing)

1. **The tiger session "LAT ISO preprocessing analysis and HTML pages"**, on this tiger host.
   - Find it with the session tools (`list_sessions` / `search_session_transcripts`, e.g. the query "LAT ISO preprocessing").
   - Read what it built and decided:
     - the `lat_20261114` run;
     - the LAT stats and page tooling under `tiger/202601_v4/lat_stats/`;
     - the focal-plane map work;
     - any pitfalls it recorded.
   - If you can't find it, say so and continue from the repo.
2. **This repo on tiger.** Run `git pull` first: `main` at `c7d0998` or later has the NERSC code. The current ad hoc
   implementation:
   - `track_cuts_and_stats.py` and `track_cuts_and_stats_parallel.py`, per (obs, wafer, band):
     - the cut cascade, as `det_<k>_<step>_ndets` columns;
     - sample flag fractions;
     - the stats DB (sqlite);
     - the per-detector T noise aggregation h5 (`--aggregate-noise T`).

     They run under MPI or a concurrent executor via `sotodlib.utils.procs_pool.get_exec_env`.
   - `tiger/202601_v4/sat_quality_reports.py` and `tiger/202601_v4/weekly/`: the SAT long-term series and weekly/monthly
     plotly reports, calibrated to K_CMB. The `weekly/` folder holds `sat_weekly_update.py`, `sat_weekly_review.py`,
     `publish_reports_site.sh` and the scrontab entry.
   - `nersc/lat_full_v1/`, the LAT full/v1 version on NERSC:
     - `lat_full_common.py`: loading, APEX PWV per obs, scan units, PWV bins;
     - `lat_full_summary.py` and `lat_full_figures.py`;
     - `lat_quality_reports.py`: a port of the SAT report format, with the metric catalogue, the PWV-expectation and
       linear-fit status rules, and per-tube plus combined scopes;
     - `merge_chunks.py` and `run_lat_20261130_cuts_stats.slurm`.
   - `tiger/202601_v4/lat_stats/lat_fp_build.py`, `lat_fp_site.py` and the `fp_*.py` scripts: the focal-plane detector
     maps. They are configured from YAML, which is a good example of the config-driven direction.
   - `nersc/LAT_FULL_V1_SESSION_PROMPT.md`: the brief for the NERSC work. Its phases and definitions show what the
     pipeline must cover.
3. **sotodlib on tiger.** Find the checkout or the installed package. Then read:
   - several `site_pipeline` scripts, e.g. `preprocess_tod.py`, `multilayer_preprocess_tod.py`, the `update_*` and
     `make_*` scripts and the `site_pipeline/util.py` helpers. Note how they handle:
     - the `get_parser` / `main` pattern;
     - logging via `util.init_logger`;
     - config YAML;
     - `procs_pool`;
     - registration as entry points in `setup.py` / `pyproject`.
   - `sotodlib/preprocess`: `preprocess_util.py`, `pcore.py` and the processes, including how archives, `valid` and
     selects are recorded.

   Follow those conventions.
4. **Coding styles.** Two sources:
   - mine: this repo and my sotodlib commits;
   - Michael McCrackan's: `git log --author=McCrackan` in sotodlib. He wrote much of the preprocess/multilayer machinery and
     the LAT full/v1 archive.

   Note the concrete style traits you'll follow.

## What the NERSC LAT full/v1 work learned that must become config, not code

- **Wafer and band layout varies by platform:**
  - SAT: ws0–ws6, with bands f090/f150.
  - LAT: 3 wafer slots per tube, from obsdb `wafer_slots_list`; MF/UHF bands f090–f280.
  - The LAT LF tube o6 (f030/f040) is archived as a single `wafer_slot 'ws.'` per band. It needed
    `--wafer-override o6=ws.`, and non-numeric slots are stored as -1.

  Tubes and platforms must be parsed or configured, not assumed. LAT obs_ids look like `obs_<ctime>_lat<tube>_<flags>`.
- **Pipeline step names and order differ by config and sotodlib version.** The cascade columns come from `process_pipe`.
  Configs also differ in which saved steps carry `valid` and which have a `select`:
  - full/v1 has no noise select, while tiger's `lat_20261114` had one;
  - `acu_drops` and `smurfgaps` are saved without selects.

  Both single-layer and init→proc (multilayer) archives exist.
- **Scale and robustness.** Full/v1 had 309k groups. A single 4-node MPI run died on a Slingshot rank-0 receive error
  and lost the in-memory aggregation. The NERSC job now:
  - splits the obs list round-robin into chunks;
  - writes a DB and aggregation per chunk, with `done` markers;
  - merges them afterwards (`merge_chunks.py`).

  A generic tool should support resumable chunks and a merge step.
- **Calibration and units.** LAT full/v1 has no abscal, so:
  - noise is in relcal-pW;
  - NET and K_CMB metrics are unavailable (the SAT reports are in K_CMB).

  Units and targets (NET targets, the mapping-efficiency baseline) must be config.
- **Weather.** PWV comes from the APEX h5 archive (`apex_pwv_*.h5`, written by `sotodlib.io.ancil`), as the median over
  each obs. Zenith PWV is used for cuts and bins, with a 2 mm dry cut and the SAT PWV bins; all of these are config.
  Never query ESO directly.
- **Reports.** The LAT and SAT reports share one structure:
  - a metric catalogue with direction, unit and section;
  - PWV-expectation or linear-fit baselines;
  - a z-score status with weather and watch rules;
  - a per-unit scope plus a combined scope;
  - manifest.json and jinja templates.

  That shared core is the obvious library candidate. Platform specifics (units, tubes vs wafers, era boundaries) are config.
- **Publishing** goes only to the site public_html, by rsync with my credentials. It stays outside sotodlib.
- **Compute.** At NERSC, single-node jobs under 4 h go on the interactive QOS. Plans should keep scheduler details out
  of the library, in driver scripts and slurm templates per site.

## Each plan should cover

- **Placement:** where each piece lives (a `site_pipeline` script, a `preprocess` util or a new submodule), with
  proposed module and script names and a sketch of the CLI and config (YAML keys).
- **Split:** what is library, what is script and what is a site-specific driver; how per-platform config replaces
  every hard-coded value above.
- **Data products and schemas:** the stats DB tables, the aggregation h5 and the per-obs PWV, and how they stay
  compatible with existing outputs.
- **Running modes:**
  - incremental weekly update vs full rebuild;
  - chunking, resume and merge;
  - MPI vs process pools.
- **Reports:** how metric computation is separated from rendering, and whether rendering belongs in sotodlib at all.
- **Rollout:** a testing strategy (small fixture archives), a migration path from the current scripts, and effort/risk
  trade-offs.

Finish with a recommended plan and open questions for me.

## Deliverable and rules

- Write the plans to `plans/sotodlib_cuts_stats_reports_plans.md` in this repo and summarize them in your reply.
  It's done when that file exists and I can pick a plan.
- Brainstorm only:
  - don't modify sotodlib;
  - don't commit or push anything;
  - don't open PRs.
- Ask before running any heavy job; light reads only.
- If a commit is asked for later, its message carries no Claude/AI attribution.
