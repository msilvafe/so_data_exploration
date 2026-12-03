#!/usr/bin/env python3
"""Per detector: in how many (obs, wafer, band) groups was it loaded, kept in the maps, or cut, and by which step.

Inputs (all existing 260702 products, read-only):
  - init-layer preprocessing archives (fp_loaded_build.ARCHIVES). Every saved step's sub-AxisManager has a
    `valid` RangesMatrix over all loaded detectors, non-empty for the detectors still alive when that step ran
    (it matches the stats-DB det_<N>_ndets cascade). The step a detector is cut at is the select between the
    last saved step where it is alive and the next one.
  - the K_CMB noise aggregation (production + weekly supplements, production wins), as in
    sat_quality_reports.build_fp_dethours: the detectors that made it into the maps for each group.
A loaded detector that survives the init layer but is not in the aggregation was cut in the proc layer (azss,
noise fit, inv_var flags), or its whole group was lost after init (no detector of the group in the aggregation).

Writes <out>/<p>_cut_attribution.npz: per band, template det ids (as fp_dethours.npz) and a (n_det, n_reason)
count matrix, plus the reason labels. Reads only the small `ends` arrays of each step's `valid`: run it in a job.

    fp_cut_attribution.py --platforms satp1 satp2 satp3 --nproc 32 --out DIR
"""

import argparse
import datetime as dt
import glob
import os
import sqlite3
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fp_loaded_build as B  # noqa: E402
import sat_quality_reports as Q  # noqa: E402

# start of the comparison period: the ISO-SAT v4 paper lists (~/repos/iso-sat/v4_paper/preprocessing/<p>/listv4_paper.txt);
# satp2 has no paper list, so its whole 260702 dataset
START = {'satp1': '2025-03-13', 'satp3': '2024-08-01', 'satp2': '2026-04-01'}

# saved init steps in pipeline order, and the select(s) between each one and the next saved step
# (iso-sat v4 preprocessing_config_260702_init.yaml process_pipe)
STEPS = ['darks', 'fp_flags', 'turnaround_flags', 'det_bias_flags', 'trends', 'jumps_slow', 'jumps_2pi',
         'glitches_pre_hwpss', 'source_flags', 'pre_hwpss_stats', 'glitches_post_hwpss', 'post_hwpss_stats',
         'ptp_flags', 'noiseT', 'tod_stats_T']
CUT_AFTER = {'darks': 'dark_dets', 'fp_flags': 'fp_flags / detcal_nan_cuts', 'turnaround_flags': 'other (init)',
             'det_bias_flags': 'det_bias_flags', 'trends': 'trends', 'jumps_slow': 'jumps (slow)',
             'jumps_2pi': 'jumps (2pi)', 'glitches_pre_hwpss': 'glitches', 'source_flags': 'source_flags (moon)',
             'pre_hwpss_stats': 'other (init)', 'glitches_post_hwpss': 'glitches', 'post_hwpss_stats': 'other (init)',
             'ptp_flags': 'ptp_flags', 'noiseT': 'noise / cut_bad_dist / relcal'}
REASONS = ['kept', 'dark_dets', 'fp_flags / detcal_nan_cuts', 'det_bias_flags', 'trends', 'jumps (slow)', 'jumps (2pi)',
           'glitches', 'source_flags (moon)', 'ptp_flags', 'noise / cut_bad_dist / relcal', 'noisy_subscan_flags',
           'other (init)', 'proc layer (azss / noise fit / inv_var)', 'group lost after init']
RIX = {r: i for i, r in enumerate(REASONS)}


def alive(g):
    """valid RangesMatrix -> bool per det (any interval)."""
    e = g['valid']['ends'][()]
    return np.diff(np.concatenate([[0], e])) > 0


# set in build() before the worker pool forks: readout id -> template index per band, and per group the template
# indices of the detectors in the aggregation (None when the group has no detector there)
RIDX, KEPT = {}, {}


def classify(g):
    """Reason per loaded detector of one archive group (CUT_AFTER labels, 'noisy_subscan_flags' or 'END')."""
    labels = B.dets_of(g)
    why = np.full(len(labels), '', dtype=object)
    prev = None
    for st in STEPS:
        if st not in g or 'valid' not in g[st]:     # a step with no saved valid (rare): skip it
            continue
        a = alive(g[st])
        if prev is not None:
            why[prev[1] & ~a & (why == '')] = CUT_AFTER[prev[0]]
        prev = (st, a)
    if prev is not None and 'noisy_dets_flags' in g and 'valid_dets' in g['noisy_dets_flags']:
        vd = g['noisy_dets_flags']['valid_dets'][()].astype(bool)
        why[prev[1] & ~vd & (why == '')] = 'noisy_subscan_flags'
    why[why == ''] = 'END'
    return labels, why


def read_file(job):
    """(path, [(obs_id, wafer, band, dataset)]) -> {band: (n_det, n_reason) counts}, groups read, unreadable, off-template."""
    path, rows = job
    cnt, n_ok, n_bad, off = {}, 0, 0, 0
    try:
        h = h5py.File(path, 'r')
    except OSError:
        return cnt, 0, len(rows), 0
    with h:
        for o, w, b, ds in rows:
            if b not in RIDX:
                continue
            try:
                labels, why = classify(h[ds])
            except (KeyError, OSError, ValueError):
                n_bad += 1
                continue
            n_ok += 1
            c = cnt.setdefault(b, np.zeros((RIDX[b][1], len(REASONS)), np.int32))
            idx = np.array([RIDX[b][0].get(x, -1) for x in labels], np.int64)
            off += int((idx < 0).sum())
            ok = idx >= 0
            idx, why = idx[ok], why[ok]
            kept = KEPT.get((o, w, b))
            end = why == 'END'
            if kept is None:
                why[end] = 'group lost after init'
            else:
                k = np.isin(idx, kept)
                why[end & k] = 'kept'
                why[end & ~k] = 'proc layer (azss / noise fit / inv_var)'
            np.add.at(c, (idx, np.array([RIX[y] for y in why], np.int64)), 1)
    return cnt, n_ok, n_bad, off


def kept_index(p, b, groups, ridx):
    """{(obs_id, wafer, band): template indices in the aggregation} (same file merge as build_fp_dethours)."""
    main = f'{Q.S.CUTS}/{p}_260702/aggregation/noise_aggregation_{b}_cmb.h5'
    if not os.path.exists(main):
        main = f'{Q.S.CUTS}/{p}_260702/aggregation/noise_aggregation_{b}.h5'
    files = [main] + sorted(glob.glob(f'{Q.WEEKLY_CMB}/{p}/noise_aggregation_{b}_cmb_*.h5'))
    res = {}
    for f in files:
        if not os.path.exists(f):
            continue
        with h5py.File(f, 'r') as h:
            oid = h['obs_ids'][:].astype(str)
            ows = h['obs_wafers'][:].astype(str)
            s, e = h['obs_starts'][:], h['obs_ends'][:]
            want = [k for k, (o, w) in enumerate(zip(oid, ows)) if (o, w, b) in groups and (o, w, b) not in res and e[k] > s[k]]
            if not want:
                continue
            lo, hi = min(s[k] for k in want), max(e[k] for k in want)
            rid, valid = h['det_ids'][lo:hi], h['valid'][lo:hi]
        for k in want:
            r, v = rid[s[k] - lo:e[k] - lo], valid[s[k] - lo:e[k] - lo]
            res[(oid[k], ows[k], b)] = np.array(sorted({ridx.get(x.decode() if isinstance(x, bytes) else str(x), -1) for x in r[v]} - {-1}),
                                                np.int64)
    return res


def build(p, nproc, out_dir, max_files=0):
    t0 = time.time()
    t_start = dt.datetime.strptime(START[p], '%Y-%m-%d').replace(tzinfo=dt.timezone.utc).timestamp()
    groups = {}
    for d in B.ARCHIVES[p]:                       # later archives win (update/temp, then metadata recovery)
        idx = f'{B.PRE}/{d}/process_archive.sqlite'
        if not os.path.exists(idx):
            continue
        con = sqlite3.connect(f'file:{idx}?mode=ro', uri=True)
        for fn, o, w, b, ds in con.execute('select files.name, map."obs:obs_id", map."dets:wafer_slot", '
                                           'map."dets:wafer.bandpass", map.dataset from map join files on map.file_id = files.id'):
            if int(o.split('_')[1]) >= t_start:
                groups[(o, w, b)] = (fn if fn.startswith('/') else f'{B.PRE}/{d}/{fn}', ds)
    r2d, z = Q._readout_to_det(p), Q.fp_data(p)
    RIDX.clear()
    KEPT.clear()
    bands = [b for b in Q.BANDS[p] if f'{b}_det_id' in z]
    for b in bands:
        tix = {k: i for i, k in enumerate(z[f'{b}_det_id'])}
        ridx = {r.decode(): tix[d.decode()] for r, d in r2d.items() if d.decode() in tix}
        RIDX[b] = (ridx, len(tix))
        KEPT.update(kept_index(p, b, groups, ridx))
    print(f'{p}: {len(groups):,} init groups since {START[p]}, {len(KEPT):,} with detectors in the aggregation '
          f'({time.time() - t0:.0f} s)', flush=True)
    by_file = {}
    for (o, w, b), (f, ds) in groups.items():
        by_file.setdefault(f, []).append((o, w, b, ds))
    jobs = list(by_file.items())
    jobs = jobs[:max_files] if max_files else jobs
    cnt = {b: np.zeros((RIDX[b][1], len(REASONS)), np.int64) for b in bands}
    n_ok = n_bad = off = 0
    with Pool(nproc) as pool:                     # fork: workers inherit RIDX and KEPT
        for c, a, bad, o in pool.imap_unordered(read_file, jobs):
            for b, m in c.items():
                cnt[b] += m
            n_ok, n_bad, off = n_ok + a, n_bad + bad, off + o
    res = {'reasons': np.array(REASONS), 'start': START[p], 'n_groups_read': n_ok, 'n_groups_unreadable': n_bad,
           'n_labels_off_template': off}
    for b in bands:
        res.update({f'{b}_det_id': z[f'{b}_det_id'], f'{b}_ufm': z[f'{b}_ufm'], f'{b}_xi': z[f'{b}_xi'],
                    f'{b}_eta': z[f'{b}_eta'], f'{b}_counts': cnt[b]})
        print(f'  {b}: ' + ', '.join(f'{r} {int(x):,}' for r, x in zip(REASONS, cnt[b].sum(0)) if x), flush=True)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(f'{out_dir}/{p}_cut_attribution.npz', **res)
    print(f'{p}: {n_ok:,} groups read, {n_bad:,} unreadable, {off:,} loaded labels off the template -> '
          f'{out_dir}/{p}_cut_attribution.npz ({time.time() - t0:.0f} s)', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--platforms', nargs='+', default=['satp1', 'satp2', 'satp3'])
    ap.add_argument('--nproc', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    ap.add_argument('--out', default='/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/never_in_maps')
    ap.add_argument('--test', type=int, default=0, help='read only N archive files per platform (smoke test)')
    a = ap.parse_args()
    for p in a.platforms:
        build(p, a.nproc, a.out, a.test)


if __name__ == '__main__':
    main()
