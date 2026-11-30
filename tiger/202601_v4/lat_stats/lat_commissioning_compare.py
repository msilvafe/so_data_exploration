#!/usr/bin/env python3
"""LAT lat_20261114 vs the LAT Commissioning Review, like for like (post-alignment data only).

1. Yield: per (obs, wafer, band) group, Sep-Dec 2025, at APEX PWV/sin(el) < 1/sin(50 deg) = 1.31 mm (the review's
   selection, slide 32): starting (detectors loaded) / 860 and final (uncut after preprocessing) / 860, per array and
   per band (median over groups, as the review's box plots), archived groups only.
2. Array NET: per scan, 1/sqrt(sum 1/array_noise_group^2)/sqrt(2) as on the page, against APEX PWV/sin(el); linear
   fit and its value at 1.31 mm, the review's operating point (slides 26-29). The review's fit values were made with
   an older abscal; they are rescaled by the ratio of abscal_cmb (lat_abscal_260519 alignment2, used here for Sep-Dec)
   to lat_abscal_250602, per UFM, weighted by each UFM's surviving detectors.
Light I/O: stats DB, obsdb, APEX PWV h5, two abscal h5 files.
Output: lat_commissioning_compare.txt, fig_lat_array_net_vs_pwv.png
"""
import glob
import os
import re
import sqlite3
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DB = '/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/lat_20261114/databases/cuts_stats_lat_20261114.sqlite'
ODB = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata/lat/lat_obsdb_240911m_local.sqlite'
OBSLIST = '/home/ms3067/repos/iso-lat/quack/preprocessing/obslist_20261114.txt'
PWV_GLOB = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata/ancil/pwv-apex/apex_pwv_*.h5'
ABS = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata/lat/manifests/abscal'
OUT = '/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/lat_20261114/analysis/figures_v6'
T0, T1 = pd.Timestamp('2025-09-01').timestamp(), pd.Timestamp('2025-12-13').timestamp()
X0 = 1 / np.sin(np.radians(50))  # 1.305 mm
BANDS = ['f090', 'f150', 'f220', 'f280']
# Commissioning Review (June 2025), read off slides 19 and 26-29 at PWV/sin(el) = 1.31 mm; uK_CMB rt s
REVIEW_FIT = {'f090': 3.50, 'f150': 4.39, 'f220': 12.1, 'f280': 33.1}
V3R0 = {'f090': (5.37, 3.74), 'f150': (6.74, 4.25), 'f220': (15.00, 11.5), 'f280': (35.88, 26.8)}  # baseline, goal
V3R8 = {'f090': (4.04, 2.57), 'f150': (4.78, 3.02), 'f220': (15.5, 9.7), 'f280': (35.0, 24.2)}    # at 1.31 mm
REVIEW_YIELD = {'f090': 0.81, 'f150': 0.77, 'f220': 0.81, 'f280': 0.68}  # band boxes, slide 32


def main():
    L = [__doc__.strip().split('\n')[0], '']
    ids = set(l.strip() for l in open(OBSLIST) if l.strip())
    o = sqlite3.connect(f'file:{ODB}?mode=ro', uri=True)
    info = pd.read_sql('select obs_id,start_time,stop_time,el_center,wafer_slots_list,stream_ids_list from obs', o)
    info = info[info.obs_id.isin(ids) & (info.start_time >= T0) & (info.start_time < T1)]
    ufm = {}
    for r in info.itertuples():
        for w, s in zip(str(r.wafer_slots_list).split(','), str(r.stream_ids_list).split(',')):
            ufm[(r.obs_id, w)] = s.replace('ufm_', '')
    # scans: tube-obs starting within 5 min of each other
    info = info.sort_values('start_time')
    sc, s0, scan = -1, -1e18, {}
    for r in info.itertuples():
        if r.start_time - s0 > 300:
            sc += 1
            s0 = r.start_time
        scan[r.obs_id] = sc
    # APEX PWV per tube-obs
    ts, pv = [], []
    for f in sorted(glob.glob(PWV_GLOB)):
        n = int(os.path.basename(f).split('_')[-1].split('.')[0])
        if 1755000000 <= n <= 1767000000:
            with h5py.File(f, 'r') as h:
                d = h['apex_pwv'][:]
            ts.append(d['timestamp']); pv.append(d['pwv'])
    t = np.concatenate(ts); p = np.concatenate(pv)
    k = np.isfinite(p) & (p > 0) & (p < 20); t, p = t[k], p[k]; s = np.argsort(t); t, p = t[s], p[s]
    pw = {}
    for r in info.itertuples():
        i0, i1 = np.searchsorted(t, [r.start_time, r.stop_time])
        if i1 > i0:
            pw[r.obs_id] = np.median(p[i0:i1]) / np.sin(np.radians(r.el_center))
    c = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    g = pd.read_sql('select obs_id,wafer,band,success,total_samples,det_0_starting_ndets n0,'
                    'det_35_tod_stats_ndets nf,noise_T_array_noise an from obs', c)
    g = g[g.obs_id.isin(info.obs_id)].copy()
    g['ufm'] = [ufm.get((a, b)) for a, b in zip(g.obs_id, g.wafer)]
    g['pwv'] = g.obs_id.map(pw)
    g['scan'] = g.obs_id.map(scan)
    g['ok'] = (g.success == 1) & (g.total_samples.fillna(0) > 0)
    g = g[g.band.isin(BANDS)]
    L.append(f'Sep-Dec groups: {len(g)}, archived {int(g.ok.sum())}, with APEX PWV {int(g.pwv.notna().sum())}')

    # ---------- 1. yield
    L += ['', '== 1. Yield per group = N / 860, archived groups, median over groups (review slide 32: per observation, '
          'detectors with a noise estimate, PWV/sin(el) < 1.31)']
    a = g[g.ok & (g.pwv < X0)].copy()
    a['y0'] = a.n0.fillna(0) / 860; a['yf'] = a.nf.fillna(0) / 860
    L.append(f'groups at PWV/sin(el) < {X0:.2f}: {len(a)} of {int(g.ok.sum())} archived')
    rows = []
    for b in BANDS:
        x = a[a.band == b]; xa = g[g.ok & (g.band == b)]
        per = x.groupby('ufm').agg(y0=('y0', 'median'), yf=('yf', 'median'), n=('yf', 'size'))
        rows.append(dict(band=b, review=REVIEW_YIELD[b], starting=x.y0.median(), final=x.yf.median(),
                         final_all_pwv=(xa.nf.fillna(0) / 860).median(),
                         final_mean_over_arrays=per.yf.mean(), lowest_arrays=', '.join(
                             f'{u} {v:.2f}' for u, v in per.yf.nsmallest(3).items())))
        L.append(f'  {b} per array (median starting / final, groups): ' + '; '.join(
            f'{u} {r.y0:.2f}/{r.yf:.2f} ({r.n})' for u, r in per.iterrows()))
    L += ['', pd.DataFrame(rows).round(3).to_string(index=False)]

    # ---------- abscal ratio new/old
    def load(v, key):
        d = h5py.File(f'{ABS}/{v}/abscals.h5', 'r')[key][:]
        return {(x.decode().replace('ufm_', ''), y.decode()): z for x, y, z in
                zip(d['dets:stream_id'], d['dets:wafer.bandpass'], d['abscal_cmb'])}
    old, new = load('lat_abscal_250602', 'abscal'), load('lat_abscal_260519', 'alignment2')
    L += ['', '== 2. abscal_cmb 260519 alignment2 / 250602, per band (median and weighted by surviving detectors)']
    ratio = {}
    for b in BANDS:
        w = g[g.ok & (g.band == b)].groupby('ufm').nf.sum()
        r = pd.Series({u: new[(u, b)] / old[(u, b)] for u in w.index if (u, b) in old and (u, b) in new})
        ww = w.reindex(r.index).fillna(0)
        ratio[b] = float((r * ww).sum() / ww.sum())
        L.append(f'  {b}: median {r.median():.3f}, detector-weighted {ratio[b]:.3f}, range {r.min():.2f}-{r.max():.2f}')

    # ---------- 3. array NET vs PWV/sin(el)
    L += ['', '== 3. Array NET per scan [uK rt s] vs APEX PWV/sin(el); linear fit over 0.4-3 mm, value at 1.31 mm']
    rows = []
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    for i, b in enumerate(BANDS):
        x = g[g.ok & (g.band == b) & g.an.notna() & (g.an > 0)]
        inv = (1 / (x.an / np.sqrt(2) * 1e6) ** 2).groupby(x.scan).sum()
        sp = x.groupby('scan').pwv.median()
        d = pd.DataFrame({'net': 1 / np.sqrt(inv), 'pwv': sp}).dropna()
        m = (d.pwv > 0.4) & (d.pwv < 3)
        cf = np.polyfit(d.pwv[m], d.net[m], 1)
        at = np.polyval(cf, X0)
        near = d.net[(d.pwv > 1.1) & (d.pwv < 1.5)].median()
        rev_new = REVIEW_FIT[b] * ratio[b]
        rows.append(dict(band=b, scans=int(m.sum()), ours_at_1p31=at, ours_median_1p1_1p5=near, ours_all_median=d.net.median(),
                         review_fit=REVIEW_FIT[b], review_on_new_abscal=rev_new, ours_over_review_new=at / rev_new,
                         v3r0_base=V3R0[b][0], v3r0_goal=V3R0[b][1], v3r8_base=V3R8[b][0], v3r8_goal=V3R8[b][1],
                         ours_over_v3r0_base=at / V3R0[b][0], ours_over_v3r8_base=at / V3R8[b][0]))
        a_ = ax[i]
        a_.scatter(d.pwv, d.net, s=6, alpha=0.3, color='#2ca02c', label='lat_20261114 scans, Sep-Dec')
        xx = np.linspace(0.4, 3, 50)
        a_.plot(xx, np.polyval(cf, xx), color='darkgreen', label=f'fit: {at:.2f} at 1.31 mm')
        a_.plot([X0], [REVIEW_FIT[b]], 'ks', ms=8, label=f'Review fit, old abscal ({REVIEW_FIT[b]})')
        a_.plot([X0], [rev_new], 'D', color='tab:orange', ms=8, label=f'Review fit x abscal ratio ({rev_new:.2f})')
        a_.axhline(V3R0[b][0], color='tab:red', lw=1, label='v3r0 baseline')
        a_.axhline(V3R0[b][1], color='tab:blue', lw=1, label='v3r0 goal')
        a_.plot([X0], [V3R8[b][0]], 'v', color='tab:red', ms=7, label='v3r8 baseline at 1.31')
        a_.plot([X0], [V3R8[b][1]], '^', color='tab:blue', ms=7, label='v3r8 goal at 1.31')
        a_.axvline(X0, color='k', ls='-.', lw=0.8)
        lo, hi = np.nanpercentile(d.net[m], [1, 90])
        a_.set_ylim(min(lo, V3R8[b][1]) * 0.9, max(hi, V3R0[b][0]) * 1.25); a_.set_xlim(0.3, 3)
        a_.set_title(f'{b} array NET per scan'); a_.set_xlabel('APEX PWV / sin(el) [mm]'); a_.set_ylabel('uK_CMB rt s')
        a_.legend(fontsize=7)
    L += [pd.DataFrame(rows).round(3).to_string(index=False)]
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_lat_array_net_vs_pwv.png', dpi=90)
    open(f'{OUT}/lat_commissioning_compare.txt', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
