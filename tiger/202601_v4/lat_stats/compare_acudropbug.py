"""Compare lat_20261114 with lat_20261114_acudropbug (acu_drops/smurfgaps buffer fix).

Both are single-layer LAT preprocess_tod runs with the same config; the second covers
2025-10-24 to 2025-12-12 only and was run with sotodlib fix-flag-buffer-shared-ranges
(RangesMatrix.buffered() in AcuDropFlags and expand_smurfgaps_flags). Compares the same
(obs, wafer, band) groups from the two cuts-and-stats DBs: archive status, detector
counts, NET, flagged-sample fractions, detector-hours and weekly mapping efficiency.

Writes a summary JSON and one figure (SAT page style, helpers from
make_lat_20261114_figures.py) to <cuts_and_stats>/lat_20261114/analysis/figures/.
Light I/O only (two sqlite DBs + obsdb).

Usage:  python compare_acudropbug.py
"""
import collections
import json
import os
import re
import sqlite3
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_lat_20261114_figures as mlf  # noqa: E402

BASE = '/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats'
RUNS = {'lat_20261114': f'{BASE}/lat_20261114/databases/cuts_stats_lat_20261114.sqlite',
        'lat_20261114_acudropbug': f'{BASE}/lat_20261114_acudropbug/databases/'
                                   'cuts_stats_lat_20261114_acudropbug.sqlite'}
OBSLIST = '/home/ms3067/repos/iso-lat/quack/preprocessing/obslist_20261114_acudropbug.txt'
OUT = f'{BASE}/lat_20261114/analysis/figures'
FLAGS = ['smurfgaps', 'acu_drops', 'turnaround_flags', 'source_flags',
         'jumps_2pi', 'jumps_slow', 'glitches']
FS, BANDS, NDES, WEEK = mlf.FS, mlf.BANDS, mlf.NDES, mlf.WEEK


def load(db, keep):
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    cols = [r[1] for r in con.execute('PRAGMA table_info(obs)')]
    fin = sorted((int(m.group(1)), c) for c in cols
                 for m in [re.match(r'^det_(\d+)_.+_ndets$', c)] if m)[-1][1]
    out = {}
    q = (f'select obs_id,wafer,band,success,failure_step,total_samples,det_0_starting_ndets,'
         f'{fin},noise_T_white_noise_q50,noise_T_array_noise,' + ','.join(FLAGS) + ' from obs')
    for r in con.execute(q):
        if r[0] not in keep:
            continue
        o, w, b, ok, fstep, ts, n0, nf, wn, an = r[:10]
        out[(o, w, b)] = dict(ok=bool(ok) and (ts or 0) > 0, fstep=fstep, ts=ts or 0, n0=n0 or 0,
                              nf=nf or 0, wn=wn, an=an,
                              fl={k: (v or 0) for k, v in zip(FLAGS, r[10:])})
    return out


def main():
    keep = {l.strip() for l in open(OBSLIST) if l.strip()}
    odb = sqlite3.connect(f'file:{mlf.ODB}?mode=ro', uri=True)
    t0 = {r[0]: r[1] for r in odb.execute('select obs_id,start_time from obs')}
    A, B = (load(RUNS[k], keep) for k in RUNS)
    res = {'n_groups': {'lat_20261114': len(A), 'lat_20261114_acudropbug': len(B)},
           'groups_only_in_one': [list(k) for k in sorted(set(A) ^ set(B))][:50]}

    common = sorted(set(A) & set(B))
    status = collections.Counter()
    changed_status = []
    for k in common:
        s = (A[k]['ok'], B[k]['ok'])
        status[f'{int(s[0])}{int(s[1])}'] += 1
        if s[0] != s[1]:
            changed_status.append([*k, A[k]['fstep'], B[k]['fstep']])
    res['archive_status_old_new'] = dict(status)
    res['changed_status'] = changed_status

    both = [k for k in common if A[k]['ok'] and B[k]['ok']]
    res['n_both_archived'] = len(both)
    dn0 = sum(A[k]['n0'] != B[k]['n0'] for k in both)
    dnf = [B[k]['nf'] - A[k]['nf'] for k in both]
    dts = sum(A[k]['ts'] != B[k]['ts'] for k in both)
    res['groups_starting_ndets_differ'] = int(dn0)
    res['groups_final_ndets_differ'] = int(sum(d != 0 for d in dnf))
    res['final_ndets_diff_sum'] = int(sum(dnf))
    res['groups_total_samples_differ'] = int(dts)

    per_band = {}
    for b in BANDS:
        kb = [k for k in both if k[2] == b]
        ts_a = sum(A[k]['ts'] for k in kb)
        ts_b = sum(B[k]['ts'] for k in kb)
        d = {'n_groups': len(kb)}
        for run, R, ts in (('old', A, ts_a), ('new', B, ts_b)):
            tot = sum(sum(R[k]['fl'].values()) for k in kb)
            d[run] = {f: 100 * sum(R[k]['fl'][f] for k in kb) / ts for f in ('acu_drops', 'smurfgaps')}
            d[run]['total_flagged'] = 100 * tot / ts
            d[run]['groups_acu_flagged'] = sum(R[k]['fl']['acu_drops'] > 0 for k in kb)
            d[run]['groups_sg_flagged'] = sum(R[k]['fl']['smurfgaps'] > 0 for k in kb)
            d[run]['det_hours_retained'] = ts / FS / 3600
            d[run]['det_hours_flag_excluded'] = (ts - tot) / FS / 3600
        # NET: per-group median white noise, relative change
        rel = np.array([B[k]['wn'] / A[k]['wn'] - 1 for k in kb
                        if A[k]['wn'] and B[k]['wn'] and A[k]['wn'] > 0])
        d['net_rel_change'] = {'n': int(rel.size), 'median': float(np.median(rel)) if rel.size else None,
                               'p1': float(np.percentile(rel, 1)) if rel.size else None,
                               'p99': float(np.percentile(rel, 99)) if rel.size else None,
                               'max_abs': float(np.max(np.abs(rel))) if rel.size else None}
        per_band[b] = d
    res['per_band'] = per_band

    # weekly: flagged fractions and mapping efficiency (as defined, and flag-excluded)
    wk = {run: {b: collections.defaultdict(lambda: np.zeros(4)) for b in BANDS} for run in ('old', 'new')}
    for k in both:
        w = mlf.week_start(t0[k[0]])
        for run, R in (('old', A), ('new', B)):
            r = R[k]
            if r['nf'] <= 10:
                continue
            tot = sum(r['fl'].values())
            wk[run][k[2]][w] += [r['ts'], tot, r['fl']['acu_drops'], r['fl']['smurfgaps']]
    res['weekly'] = {}
    for b in BANDS:
        res['weekly'][b] = {}
        for w in sorted(wk['old'][b]):
            o, n = wk['old'][b][w], wk['new'][b][w]
            res['weekly'][b][w.strftime('%Y-%m-%d')] = {
                'map_eff_pct': 100 * o[0] / FS / (NDES[b] * WEEK),
                'map_eff_flag_excl_old_pct': 100 * (o[0] - o[1]) / FS / (NDES[b] * WEEK),
                'map_eff_flag_excl_new_pct': 100 * (n[0] - n[1]) / FS / (NDES[b] * WEEK),
                'flag_total_old_pct': 100 * o[1] / o[0], 'flag_total_new_pct': 100 * n[1] / n[0],
                'acu_old_pct': 100 * o[2] / o[0], 'acu_new_pct': 100 * n[2] / n[0],
                'sg_old_pct': 100 * o[3] / o[0], 'sg_new_pct': 100 * n[3] / n[0]}

    os.makedirs(OUT, exist_ok=True)
    with open(f'{OUT}/compare_acudropbug_lat_20261114.json', 'w') as f:
        json.dump(res, f, indent=1, default=str)

    # ---------------- figure: weekly flagged-sample fraction, before/after the fix
    mlf.VERSION = 'lat_20261114_acudropbug'
    fig, axes = mlf.combined_grid()
    times = []
    series = [('flag_total', 'o', '-', 'all sample flags'),
              ('acu', 's', '--', 'acu_drops'),
              ('sg', '^', ':', 'smurfgaps')]
    colors = {'old': '#7f7f7f', 'new': mlf.STYLE['line']}
    names = {'old': 'bug', 'new': 'fixed'}
    for i, (ax, b) in enumerate(zip(axes, BANDS)):
        ws = sorted(res['weekly'][b])
        x = [mlf.utc(*map(int, w.split('-'))) for w in ws]
        times += x
        for run in ('old', 'new'):
            for key, mk, ls, lab in series:
                y = [res['weekly'][b][w][f'{key}_{run}_pct'] for w in ws]
                ax.plot(x, y, marker=mk, linestyle=ls, color=colors[run], linewidth=2, markersize=7,
                        alpha=0.85, label=f'{names[run]}: {lab}')
        ax.set_ylim(0, 35)
        mlf.finish_ax(ax, b, 'Week Starting', 'Flagged Samples (%)', legend_loc='upper center',
                      legend_fs=9)
        if i == 0:
            ax.legend(loc='upper center', fontsize=9, ncol=2, title_fontsize=9,
                      title='lat_20261114 (grey) vs lat_20261114_acudropbug (green)')
        else:
            ax.get_legend().remove()
    mlf.unify_xlim(axes, times)
    mlf.save(fig, 'Flagged Samples With and Without the Buffer Fix',
             f'{OUT}/lat_flagged_samples_acudropbug_vs_lat_20261114.png',
             r'Flagged Samples $=\;\dfrac{\sum \mathrm{flagged\ detector\ samples\ in\ week}}'
             r'{\sum \mathrm{valid\ detector\ samples\ in\ week}}\times100\%$   '
             r'(same (obs, wafer, band) groups, archived in both runs, > 10 dets)')

    print(json.dumps({k: v for k, v in res.items() if k != 'weekly'}, indent=1, default=str))


if __name__ == '__main__':
    main()
