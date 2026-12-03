#!/usr/bin/env python3
"""Focal-plane maps of the detectors that never reach the maps over a long period, per platform.

Two figures per platform (both bands side by side), from the ISO-v4 paper period start to --stop:
  <p>_never_loaded.png   template detectors never loaded on any day: not in the dets axis of any init-archive
                         group (not tuned/biased, or no det_match/det_cal) -- longterm/<p>/fp_loaded.npz
  <p>_always_cut.png     detectors loaded on at least one day but never kept (no detector-hours in
                         longterm/<p>/fp_dethours.npz), coloured by how many days they were loaded
  <p>_always_cut_reason.png  the same detectors coloured by the cut step that removes them most often, and the
                         never-loaded map split by det_match status (needs the fp_cut_attribution.py outputs)
The template is every optical detector of the band in the focal plane of the UFMs that produced data in the
period (sat_quality_reports.build_fp_dethours). Also writes <p>_never_in_maps_per_ufm.csv.

    fp_never_in_maps_plots.py [--platforms satp1 satp2 satp3] [--stop 2026-11-30] [--out-dir DIR]
"""

import argparse
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

import sat_quality_reports as Q  # noqa: E402

UTC = dt.timezone.utc
# ISO-v4 paper lists (~/repos/iso-sat/v4_paper/preprocessing/<p>/listv4_paper.txt); satp2 has none: its whole 260702 dataset
REASONS_DIR = '/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/never_in_maps'   # fp_cut_attribution.py + summarize step
# dominant cut step of always-cut detectors -> (legend label, colour); small categories go to 'other'
REASON_STYLE = [('fp_flags / detcal_nan_cuts', 'fp_flags / detcal_nan_cuts (no pointing or NaN det_cal)', '#d95f02'),
                ('ptp_flags', 'ptp_flags', '#1b9e77'),
                ('noise / cut_bad_dist / relcal', 'noise bounds / cut_bad_dist / relcal missing', '#7570b3'),
                ('proc layer (azss / noise fit / inv_var)', 'proc layer (azss / noise fit / inv_var)', '#e7298a'),
                ('det_bias_flags', 'det_bias_flags', '#66a61e'),
                ('other', 'other (dark, trends, jumps, glitches, moon, noisy subscans, group lost)', '#7f7f7f')]
LABEL = {}            # platform key -> title text (default: the key itself)
ATTR_SCRIPT = 'fp_cut_attribution.py'   # named in the always-cut-by-step caption
PERIOD_NOTE = {'satp1': 'ISO-v4 paper period start to now', 'satp3': 'ISO-v4 paper period start to now',
               'satp2': 'all satp2 260702 data; no paper period'}
START = {'satp1': '2025-03-13', 'satp3': '2024-08-01', 'satp2': '2026-04-01'}


def day(s):
    return int(dt.datetime.strptime(s, '%Y-%m-%d').replace(tzinfo=UTC).timestamp() // Q.DAY)


def per_band(p, b, d0, d1):
    z, zl = Q.fp_data(p), Q.fp_loaded(p)
    ud = z[f'{b}_ufm_day_d']
    active = np.unique(z[f'{b}_ufm_day_u'][(ud >= d0) & (ud < d1)])
    uf = z[f'{b}_ufm']
    t = np.isin(uf, active)
    n = len(uf)
    cd = z[f'{b}_cell_day']
    m = (cd >= d0) & (cd < d1)
    kept_s = np.bincount(z[f'{b}_cell_det'][m], weights=z[f'{b}_cell_s'][m], minlength=n)
    ld = zl[f'{b}_load_day']
    ml = (ld >= d0) & (ld < d1)
    load_days = np.bincount(zl[f'{b}_load_det'][ml], minlength=n)
    return dict(ufm=uf, t=t, xi=np.degrees(z[f'{b}_xi']), eta=np.degrees(z[f'{b}_eta']),
                never_loaded=t & (load_days == 0), always_cut=t & (load_days > 0) & (kept_s == 0),
                kept=t & (kept_s > 0), load_days=load_days, last_load=ld.max() if ml.any() else None)


def reasons(p, b):
    f = f'{REASONS_DIR}/{p}_{b}_never_in_maps_reasons.npz'
    return dict(np.load(f, allow_pickle=True)) if os.path.exists(f) else None


def draw(p, bands, data, kind, period, out):
    fig, axes = plt.subplots(1, len(bands), figsize=(13.5, 7.4), dpi=110, squeeze=False)
    sc = None
    for ax, b in zip(axes[0], bands):
        d = data[b]
        t = d['t']
        sel = d['always_cut' if kind == 'always_cut_reason' else kind]
        ax.scatter(d['xi'][t], d['eta'][t], s=5, c='#e3e3e3', lw=0, zorder=1)
        rz = reasons(p, b)
        if kind == 'never_loaded' and rz is not None:
            nm = rz['no_det_match']
            ax.scatter(d['xi'][sel & nm], d['eta'][sel & nm], marker='+', s=16, c=Q.FP_NOT_LOADED, lw=0.9, zorder=2,
                       label=f'no det_match assignment ({int((sel & nm).sum())})')
            ax.scatter(d['xi'][sel & ~nm], d['eta'][sel & ~nm], marker='x', s=13, c='#e08214', lw=0.9, zorder=2,
                       label=f'has a det_match assignment, never loaded ({int((sel & ~nm).sum())})')
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.11), fontsize=8.5, frameon=False, markerscale=1.5)
        elif kind == 'never_loaded':
            ax.scatter(d['xi'][sel], d['eta'][sel], marker='+', s=16, c=Q.FP_NOT_LOADED, lw=0.9, zorder=2)
        elif kind == 'always_cut_reason':
            dom = np.array([x if x in {r for r, _, _ in REASON_STYLE} else 'other' for x in rz['dominant']])
            for r, lab, col in REASON_STYLE:
                m = sel & (dom == r)
                if m.any():
                    ax.scatter(d['xi'][m], d['eta'][m], marker='x', s=14, c=col, lw=1.0, zorder=2, label=f'{lab} ({int(m.sum())})')
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.11), fontsize=8, frameon=False, markerscale=1.5)
        else:
            sc = ax.scatter(d['xi'][sel], d['eta'][sel], marker='x', s=14, lw=0.9, zorder=2,
                            c=np.maximum(d['load_days'][sel], 1), cmap='viridis_r', norm=LogNorm(vmin=1, vmax=max(2, d['load_days'].max())))
        for u in np.unique(d['ufm'][t]):
            mu = t & (d['ufm'] == u)
            ax.text(np.median(d['xi'][mu]), np.max(d['eta'][mu]) + 0.012 * np.ptp(d['eta'][t]), f'{u.replace("ufm_", "")}: {int((sel & mu).sum())}/{int(mu.sum())}',
                    ha='center', va='bottom', fontsize=9, color='#333', zorder=3)
        ax.set_aspect('equal')
        ax.set_xlabel(f'{b}: xi [deg]')
        ax.set_ylabel('eta [deg]')
        ax.grid(color='#f0f0f0')
        ax.set_axisbelow(True)
        ax.set_title(f'{b}: {int(sel.sum())} of {int(t.sum())} template detectors ({100 * sel.sum() / max(t.sum(), 1):.1f}%)', fontsize=12)
    what = {'never_loaded': 'never loaded in any observation', 'always_cut': 'loaded at least once but never kept (always cut)',
            'always_cut_reason': 'always cut, by the step that cuts them most often'}[kind]
    fig.suptitle(f'{LABEL.get(p, p)}: detectors {what}\n{period}', fontsize=15, fontweight='bold')
    if sc is not None:
        cb = fig.colorbar(sc, ax=list(axes[0]), fraction=0.025, pad=0.02)
        cb.set_label('days on which the detector was loaded')
    note = {'never_loaded': 'Not in the dets axis of any init-layer preprocessing group. Purple +: no readout channel is assigned to the '
                            'detector in any det_match version (never matched to a tuned resonator); orange x: assigned, but never '
                            'returned by get_meta (e.g. no det_cal). ',
            'always_cut': 'x: loaded (in an init-layer preprocessing group) but cut in every group, so no detector-hours in the maps. ',
            'always_cut_reason': f'Colour: the cut step that removed the detector in most of its groups ({ATTR_SCRIPT}). '}[kind]
    fig.text(0.5, 0.015 if kind == 'always_cut' else -0.11, note + 'Grey: all template detectors of the band on the UFMs observing in the period. '
             'Labels: UFM: count / template detectors.', ha='center', fontsize=9, color='#444', wrap=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--platforms', nargs='+', default=['satp1', 'satp2', 'satp3'])
    ap.add_argument('--stop', default='2026-11-30', help='period end (exclusive), YYYY-MM-DD')
    ap.add_argument('--out-dir', default=f'{HERE}/never_in_maps')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    d1 = day(a.stop)
    for p in a.platforms:
        d0 = day(START[p])
        bands = [b for b in Q.BANDS[p] if f'{b}_det_id' in Q.fp_data(p)]
        data = {b: per_band(p, b, d0, d1) for b in bands}
        period = f'{START[p]} → {a.stop} ({PERIOD_NOTE.get(p, "")})'
        kinds = ('never_loaded', 'always_cut') + (('always_cut_reason',) if all(reasons(p, b) is not None for b in bands) else ())
        for kind in kinds:
            draw(p, bands, data, kind, period, f'{a.out_dir}/{p}_{kind}.png')
        rows = []
        for b in bands:
            d = data[b]
            for u in np.unique(d['ufm'][d['t']]):
                mu = d['t'] & (d['ufm'] == u)
                rows.append(dict(platform=p, band=b, ufm=u, template=int(mu.sum()), never_loaded=int((d['never_loaded'] & mu).sum()),
                                 always_cut=int((d['always_cut'] & mu).sum()), kept_at_least_once=int((d['kept'] & mu).sum()),
                                 always_cut_median_load_days=float(np.median(d['load_days'][d['always_cut'] & mu])) if (d['always_cut'] & mu).any() else np.nan))
        df = pd.DataFrame(rows)
        df.to_csv(f'{a.out_dir}/{p}_never_in_maps_per_ufm.csv', index=False)
        tot = df.groupby('band')[['template', 'never_loaded', 'always_cut', 'kept_at_least_once']].sum()
        print(f'{p} {period}\n{tot.to_string()}\n')


if __name__ == '__main__':
    main()
