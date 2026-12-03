#!/usr/bin/env python3
"""Figures for the lat_20261130 data-summary page (LAT full/v1, post-alignment: 2025-09-01 .. 2026-11-20).

Adapted from tiger/202601_v4/lat_stats/make_lat_20261114_figures.py and the section-5 script: same SAT-page
style (scatter + weekly line + dashed average, one panel per band), from 2025-09-01 on, with the
eras shaded and the relcal segment boundaries marked, 6 bands (LF counts only), designed detectors by month,
noise in relcal-pW (no abscal, so no K_CMB NET, depth or v3r7 lines). Definitions: lat_full_common.py.
Run under srun, not on a login node.

Usage: python lat_full_figures.py [--out DIR]
"""
import argparse
import collections
import os
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

import lat_full_common as C

TEL = 'lat'
STYLE = {'scatter': '#2ca02c', 'line': 'darkgreen'}
ERA_COL = {'commissioning': '#f2f2f2', 'iso_pre': '#fde9d9', 'iso_post': '#e2efda', 'pre_aso_2026': '#f2f2f2',
           'aso': '#ddebf7'}
ERA_SHORT = {'commissioning': 'Commissioning', 'iso_pre': 'ISO pre-align', 'iso_post': 'ISO post-align',
             'pre_aso_2026': 'pre-ASO', 'aso': 'ASO'}


def decorate(ax, label_eras=True):
    """Shade the eras, mark the relcal segment starts, and label the eras at the top."""
    for e, (a, b) in C.ERAS.items():
        ax.axvspan(C.ts2dt(a), C.ts2dt(b), color=ERA_COL[e], alpha=0.6, zorder=0, lw=0)
        if label_eras:
            ax.text(C.ts2dt((a + b) / 2), 1.0, ERA_SHORT[e], transform=ax.get_xaxis_transform(), ha='center',
                    va='bottom', fontsize=8, color='0.35')
    for f, lo, hi in C.relcal_segments():
        if lo > C.START:
            ax.axvline(C.ts2dt(lo), color='0.4', ls=':', lw=1, zorder=1)


def finish(ax, title, ylabel, legend_loc='best', fs=8):
    ax.set_title(title, fontsize=13, fontweight='bold', pad=14)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax.set_xlim(C.utc(2025, 8, 20), C.utc(2026, 11, 30))
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.set_axisbelow(True)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc=legend_loc, fontsize=fs)


def grid(bands):
    if len(bands) == 4:
        fig, axes = plt.subplots(2, 2, figsize=(22, 11), squeeze=False)
    else:
        fig, axes = plt.subplots(3, 2, figsize=(22, 16), squeeze=False)
    return fig, dict(zip(bands, axes.ravel()))


def save(fig, title, path, formula=None):
    fig.suptitle(f'{title}: {TEL} - {C.VERSION}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if formula:
        fig.text(0.5, -0.01, formula, ha='center', va='top', fontsize=11)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {path}')


def weekly(pts, how=np.mean):
    wk = collections.defaultdict(list)
    for t, v in pts:
        wk[C.week_start(t)].append(v)
    return gap_break(sorted(wk), [how(wk[k]) for k in sorted(wk)])


def gap_break(x, y, days=21):
    """Insert a NaN between points more than `days` apart so lines don't bridge months without data."""
    ox, oy = [], []
    for i, (a, b) in enumerate(zip(x, y)):
        if i and (a - x[i - 1]).total_seconds() > days * 86400:
            ox.append(x[i - 1] + (a - x[i - 1]) / 2)
            oy.append(np.nan)
        ox.append(a)
        oy.append(b)
    return ox, oy


def robust_ylim(ax, vals, q=0.99, extra=()):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if v.size:
        hi = max(np.quantile(v, q), *extra) if extra else np.quantile(v, q)
        ax.set_ylim(0, 1.1 * hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=f'{C.ANALYSIS}/figures')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    D = C.load()
    info, rows, ids, ndes = D['info'], D['rows'], D['ids'], D['ndes']
    A = [r for r in rows if r['ok']]
    G = [r for r in A if r['nf'] > 10]
    scan_t = D['scan_start']
    scan_m = {s: C.month_key(t) for s, t in scan_t.items()}
    out = lambda n: f'{args.out}/lat_{n}_{C.VERSION}.png'

    # ---------------- detector yield (MF/UHF)
    yld = {b: collections.defaultdict(float) for b in C.MFUHF}
    for r in G:
        if r['b'] in yld:
            yld[r['b']][r['scan']] += r['nf']
    fig, ax = grid(C.MFUHF)
    for b in C.MFUHF:
        pts = sorted((scan_t[s], n / ndes[(scan_m[s], b)]) for s, n in yld[b].items())
        wx, wy = weekly(pts)
        decorate(ax[b])
        ax[b].scatter([C.ts2dt(t) for t, _ in pts], [v for _, v in pts], s=8, alpha=0.25, color=STYLE['scatter'],
                      label='per scan')
        ax[b].plot(wx, wy, 'o-', lw=1.5, ms=4, color=STYLE['line'], label='weekly mean')
        ax[b].axhline(0.7, color='red', ls='--', lw=1.5, label='Baseline (0.7)')
        ax[b].axhline(0.8, color='orange', ls='--', lw=1.5, label='Goal (0.8)')
        ax[b].set_ylim(0, 1)
        finish(ax[b], b, 'uncut dets / designed', 'lower left')
    save(fig, 'Detector Yield', out('detector_yield'),
         r'Yield $=\sum_{\mathrm{tubes\ in\ scan}} N_{\mathrm{uncut}}\ /\ (860\times N_{\mathrm{UFM}}$ of the band in obsdb that month$)$;'
         ' groups with <= 10 uncut dets excluded. Shading: eras; dotted lines: relcal segment starts.')

    # ---------------- mapping efficiency (MF/UHF), flagged samples removed
    detsec = {b: collections.defaultdict(float) for b in C.BANDS}
    for r in G:
        detsec[r['b']][C.week_start(r['t'])] += (r['ts'] - r['fl'].sum()) / C.FS
    fig, ax = grid(C.MFUHF)
    for b in C.MFUHF:
        wx = sorted(detsec[b])
        wx = [k for k in wx if C.week_ndes_seconds(ndes, k, b) > 0]
        wy = [100 * detsec[b][k] / C.week_ndes_seconds(ndes, k, b) for k in wx]
        decorate(ax[b])
        ax[b].plot(*gap_break(wx, wy), 'o-', lw=1.5, ms=4, color=STYLE['line'], label='weekly mapping efficiency')
        ax[b].axhline(14, color='red', ls='--', lw=1.5, label='Baseline (0.7×0.2 = 14%)')
        ax[b].axhline(16, color='orange', ls='--', lw=1.5, label='Goal (0.8×0.2 = 16%)')
        ax[b].set_ylim(0, max(45, 1.1 * max(wy)))
        finish(ax[b], b, 'mapping efficiency (%)', 'upper left')
    save(fig, 'Mapping Efficiency', out('mapping_efficiency'),
         r'Mapping efficiency $=\sum(\mathrm{total\_samples}-\mathrm{flagged})/f_{\mathrm{samp}}\ /\ (N_{\mathrm{designed}}\times\mathrm{seconds\ in\ week})$;'
         ' weeks are Sunday-Sunday UTC; flagged samples removed (the lat_20261114 page did not).')

    # ---------------- observing efficiency (3 curves, all tubes of the band's flavour)
    weeks, w = [], C.week_start(min(info[o][0] for o in ids))
    while w.timestamp() < C.ERAS['aso'][1]:
        weeks.append(w)
        w = C.ts2dt(w.timestamp() + C.WEEK)
    fig, ax = grid(C.BANDS)
    wi = {w: i for i, w in enumerate(weeks)}
    for b in C.BANDS:
        c1, c2, c3 = np.zeros(len(weeks)), np.zeros(len(weeks)), np.zeros(len(weeks))
        for u in C.scan_units([r for r in D['rows'] if r['b'] == b], D).values():
            i = wi.get(C.week_start(u['t']))
            if i is None:
                continue
            c1[i] += u['dur'] * u['c1']
            c2[i] += u['dur'] * u['c2']
            c3[i] += u['dur'] * u['unflag'] * u['c2']
        c1, c2, c3 = (100 * c / C.WEEK for c in (c1, c2, c3))
        decorate(ax[b])
        for (mk, ls, lab), c in zip([('o', '-', 'all CMB scans with detectors'), ('s', '--', '+ PWV < 2 mm, > 10 dets'),
                                     ('^', ':', '+ excluding flagged samples')], (c1, c2, c3)):
            ax[b].plot(weeks, c, marker=mk, ls=ls, color=STYLE['line'], lw=1.2, ms=3, alpha=0.85, label=lab)
        ax[b].axhline(20, color='black', ls=':', lw=1.5, label='20% benchmark')
        ax[b].set_ylim(0, 100)
        finish(ax[b], b, 'observing efficiency (%)', 'upper left')
    save(fig, 'Observing Efficiency', out('observing_efficiency'),
         'Per scan (tube-obs starting within 5 min; time = union of its tube-obs with the band), summed over the week / 168 h. '
         'Curve 2 as the SAT wiki: zenith APEX PWV < 2 mm (unknown counts as dry) and > 10 final detectors in the band.')

    # ---------------- preprocessing efficiency (denominator: get_meta-loaded dets x duration)
    lc = sqlite3.connect(f'file:{C.LOADED}?mode=ro', uri=True)
    arch = {(r['o'], r['w'], r['b']) for r in A}
    ld_all = {b: collections.defaultdict(float) for b in C.BANDS}
    ld_arch = {b: collections.defaultdict(float) for b in C.BANDS}
    for o, wf, b, n in lc.execute('select obs_id, wafer, band, n_dets_loaded from loaded'):
        if o in info and b in ld_all:
            k = C.week_start(info[o][0])
            ld_all[b][k] += n * (info[o][1] - info[o][0])
            if (o, wf, b) in arch:
                ld_arch[b][k] += n * (info[o][1] - info[o][0])
    fig, ax = grid(C.BANDS)
    for b in C.BANDS:
        wx = sorted(k for k in ld_all[b] if ld_all[b][k] > 0)
        num = np.array([detsec[b].get(k, 0.0) for k in wx])
        da, dr = np.array([ld_all[b][k] for k in wx]), np.array([ld_arch[b][k] for k in wx])
        decorate(ax[b])
        ax[b].plot(*gap_break(wx, list(100 * num / da)), 'o-', lw=1.5, ms=4, color=STYLE['line'],
                   label=f'all groups (whole range {100*num.sum()/da.sum():.1f}%)')
        ok = dr > 0
        ax[b].plot(*gap_break(list(np.array(wx)[ok]), list(100 * num[ok] / dr[ok])), 's--', lw=1.2, ms=4, color=STYLE['line'], alpha=0.5,
                   mfc='none', label=f'archived groups only ({100*num.sum()/dr.sum():.1f}%)')
        ax[b].set_ylim(0, 100)
        finish(ax[b], b, 'preprocessing efficiency (%)', 'lower left')
    save(fig, 'Preprocessing Efficiency', out('preprocessing_efficiency'),
         r'$\sum$ det-seconds into the map / $\sum_{\mathrm{groups}} N_{\mathrm{get\_meta\ loads}}\times$ duration')

    # ---------------- per-detector NET-equivalent [aW rt s]
    netg = {b: [] for b in C.BANDS}
    for r in G:
        if r['wn'] and r['wn'] > 0:
            netg[r['b']].append((r['t'], r['wn'] / np.sqrt(2) * C.TO_AW))
    fig, ax = grid(C.BANDS)
    for b in C.BANDS:
        pts = sorted(netg[b])
        wx, wy = weekly(pts, np.median)
        med = float(np.median([v for _, v in pts]))
        decorate(ax[b])
        ax[b].scatter([C.ts2dt(t) for t, _ in pts], [v for _, v in pts], s=4, alpha=0.15, color=STYLE['scatter'],
                      label='per (obs, wafer) group median')
        ax[b].plot(wx, wy, 'o-', lw=1.5, ms=4, color=STYLE['line'], label='weekly median')
        ax[b].axhline(med, color=STYLE['line'], ls='--', lw=1.5, alpha=0.6, label=f'median ({med:.1f} aW·√s)')
        robust_ylim(ax[b], [v for _, v in pts], 0.98)
        finish(ax[b], b, 'NET-equivalent (aW·√s, relcal-pW)', 'upper left')
    save(fig, 'White Noise (relcal-pW)', out('white_noise'),
         r'NET-equivalent = median T white noise (10-20 Hz) of the group / $\sqrt{2}$, in relcal-pW (1 aW = $10^{-6}$ pW).'
         ' No abscal in this context, so no K_CMB values or v3r7 lines.')

    # ---------------- array NET-equivalent per scan (robust)
    AR = {b: collections.defaultdict(float) for b in C.BANDS}
    for r in G:
        if r['wn'] and r['wn'] > 0 and not r['lowmed']:
            AR[r['b']][r['scan']] += r['nf'] / (r['wn'] / np.sqrt(2) * C.TO_AW) ** 2
    fig, ax = grid(C.BANDS)
    for b in C.BANDS:
        pts = sorted((scan_t[s], 1 / np.sqrt(v)) for s, v in AR[b].items())
        wx, wy = weekly(pts, np.median)
        med = float(np.median([v for _, v in pts]))
        decorate(ax[b])
        ax[b].scatter([C.ts2dt(t) for t, _ in pts], [v for _, v in pts], s=8, alpha=0.25, color=STYLE['scatter'],
                      label='per scan')
        ax[b].plot(wx, wy, 'o-', lw=1.5, ms=4, color=STYLE['line'], label='weekly median')
        ax[b].axhline(med, color=STYLE['line'], ls='--', lw=1.5, alpha=0.6, label=f'median ({med:.3f} aW·√s)')
        robust_ylim(ax[b], [v for _, v in pts], 0.98)
        finish(ax[b], b, 'array NET-equivalent (aW·√s, relcal-pW)', 'upper right')
    save(fig, 'Array NET-equivalent (relcal-pW)', out('array_net'),
         r'Per scan: $1/\sqrt{\sum_{\mathrm{groups}} N_{\mathrm{final}}/\mathrm{NET_{eq,med}}^2}$, groups with median < 0.3x the band median left out. The array grows from 12 MF / 6 UHF UFMs (2025) to 24 / 11 (2026).')

    # ---------------- monthly retention and detector-hours
    acq = {b: collections.defaultdict(float) for b in C.BANDS}
    ret = {b: collections.defaultdict(float) for b in C.BANDS}
    for r in A:
        m = C.month_start(r['t'])
        acq[r['b']][m] += r['n0'] * r['dur'] / 3600
        if r['nf'] > 10:
            ret[r['b']][m] += (r['ts'] - r['fl'].sum()) / C.FS / 3600
    fig, ax = grid(C.BANDS)
    for b in C.BANDS:
        ms = [m for m in sorted(acq[b]) if acq[b][m] > 0]
        a, c = np.array([acq[b][m] for m in ms]), np.array([ret[b][m] for m in ms])
        decorate(ax[b])
        ax[b].plot(*gap_break(ms, list(100 * c / a), 45), 'o-', lw=1.5, ms=5, color=STYLE['line'], label='monthly retention')
        ax[b].axhline(100 * c.sum() / a.sum(), color=STYLE['line'], ls='--', lw=1.5, alpha=0.6,
                      label=f'whole range ({100*c.sum()/a.sum():.1f}%)')
        ax[b].set_ylim(0, 100)
        finish(ax[b], b, 'data retention (%)', 'lower left')
    save(fig, 'Data Retention', out('data_retention'),
         'Retained (flag-free detector-hours of groups with > 10 dets) / acquired (starting dets × duration), archived groups only.')
    fig, ax = grid(C.BANDS)
    for b in C.BANDS:
        ms = sorted(acq[b])
        a = np.array([acq[b][m] for m in ms]) / 1e3
        c = np.array([ret[b].get(m, 0.0) for m in ms]) / 1e3
        decorate(ax[b])
        ax[b].plot(*gap_break(ms, list(a), 45), 's--', lw=1.2, ms=5, color=STYLE['line'], alpha=0.55, mfc='none',
                   label=f'acquired (total {a.sum():.0f}k)')
        ax[b].plot(*gap_break(ms, list(c), 45), 'o-', lw=1.5, ms=5, color=STYLE['line'], label=f'retained (total {c.sum():.0f}k)')
        ax[b].set_ylim(bottom=0)
        finish(ax[b], b, '10$^3$ detector-hours', 'upper left')
    save(fig, 'Detector-Hours Acquired and Retained', out('detector_hours'))

    # ---------------- monthly attrition by cause
    err = C.read_errlog({(r['o'], r['w'], r['b']) for r in rows if not r['ok']})
    cats = ['archived', 'LoaderError: no metadata record', 'all dets cut: calibrate', 'all dets cut: glitches',
            'all dets cut: other step', 'crash', 'not attempted']
    cols = ['#2ca02c', '#d62728', '#ff7f0e', '#9467bd', '#8c564b', '#7f7f7f', '#000000']
    cnt = collections.defaultdict(collections.Counter)
    for r in rows:
        m = r['month']
        if r['ok']:
            cnt[m]['archived'] += 1
            continue
        k = (r['o'], r['w'], r['b'])
        why = err[k][1] if k in err else 'not attempted'
        if why.startswith('all dets cut') and why not in cats:
            why = 'all dets cut: other step'
        if why.startswith('crash'):
            why = 'crash'
        cnt[m][why] += 1
    months = sorted(cnt)
    fig, axx = plt.subplots(figsize=(18, 7))
    bottom = np.zeros(len(months))
    xs = np.arange(len(months))
    for c, col in zip(cats, cols):
        v = np.array([cnt[m][c] for m in months], float)
        axx.bar(xs, v, bottom=bottom, color=col, width=0.8, label=c, edgecolor='white', lw=0.5)
        bottom += v
    for j, m in enumerate(months):
        axx.text(j, bottom[j], f"{100*cnt[m]['archived']/sum(cnt[m].values()):.0f}%", ha='center', va='bottom', fontsize=9)
    axx.set_xticks(xs)
    axx.set_xticklabels(months, rotation=45, ha='right')
    axx.set_ylabel('expected (obs, wafer, band) groups')
    axx.grid(True, axis='y', alpha=0.3, ls=':')
    axx.legend(loc='upper left', fontsize=9)
    save(fig, 'Groups per Month by Outcome', out('monthly_attrition'),
         'Expected = tube-obs × obsdb wafer_slots_list × bands (o6: one ws. group per band); outcome from the archive and '
         'errlog.txt (last entry); label = % archived.')

    # ---------------- sample flags, weekly share by type
    fl_w = {b: collections.defaultdict(lambda: np.zeros(len(C.FLAGS) + 1)) for b in C.BANDS}
    for r in A:
        x = fl_w[r['b']][C.week_start(r['t'])]
        x[:-1] += r['fl']
        x[-1] += r['ts']
    fig, ax = grid(C.BANDS)
    show = ['turnaround_flags', 'glitches', 'acu_drops', 'smurfgaps']
    for b in C.BANDS:
        wx = sorted(k for k in fl_w[b] if fl_w[b][k][-1] > 0)
        decorate(ax[b])
        tot = [100 * fl_w[b][k][:-1].sum() / fl_w[b][k][-1] for k in wx]
        ax[b].plot(*gap_break(wx, tot), 'o-', lw=1.5, ms=4, color='black', label='all flags')
        for f, mk in zip(show, ('s', '^', 'v', 'D')):
            i = C.FLAGS.index(f)
            ax[b].plot(*gap_break(wx, [100 * fl_w[b][k][i] / fl_w[b][k][-1] for k in wx]), marker=mk, lw=1, ms=3, label=f)
        ax[b].set_ylim(0, max(10, 1.1 * np.quantile(tot, 0.99)))
        finish(ax[b], b, 'flagged samples (% of total_samples)', 'upper left')
    save(fig, 'Flagged Samples', out('flagged_samples'),
         'Weekly flagged / total_samples (total_samples = final dets × samples, flagged included). Flag counts are disjoint.')

    # ---------------- section 5: calibration coverage and weekly outcome
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(18, 8), gridspec_kw=dict(height_ratios=[1, 3]), sharex=True)
    for i, (f, lo, hi) in enumerate(C.relcal_segments()):
        lo2, hi2 = max(lo, C.ts(2025, 8, 20)), min(hi, C.ts(2026, 11, 30))
        if hi2 <= lo2:
            continue
        a1.barh(0, C.ts2dt(hi2) - C.ts2dt(lo2), left=C.ts2dt(lo2), color=f'C{i}', height=0.6)
        a1.text(C.ts2dt((lo2 + hi2) / 2), 0, f.replace('.h5', ''), ha='center', va='center', fontsize=9, color='white')
    a1.set_yticks([0])
    a1.set_yticklabels(['relcal 261118r1'])
    a1.set_title('relcal segments (gaps have no record) and expected groups per week by outcome', fontsize=12)
    wk = collections.defaultdict(collections.Counter)
    for r in rows:
        k = C.week_start(r['t'])
        if r['ok']:
            wk[k]['archived'] += 1
        else:
            key = (r['o'], r['w'], r['b'])
            why = err[key][1] if key in err else 'not attempted'
            wk[k]['LoaderError' if why.startswith('LoaderError') else ('not attempted' if why == 'not attempted' else 'other loss')] += 1
    wx = sorted(wk)
    bottom = np.zeros(len(wx))
    for c, col in (('archived', '#2ca02c'), ('LoaderError', '#d62728'), ('other loss', '#9467bd'), ('not attempted', 'k')):
        v = np.array([wk[k][c] for k in wx], float)
        a2.bar(wx, v, bottom=bottom, width=6, color=col, label=c)
        bottom += v
    decorate(a2, label_eras=False)
    a2.set_ylabel('expected groups per week')
    a2.legend(loc='upper left', fontsize=9)
    a2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    a2.set_xlim(C.utc(2025, 8, 20), C.utc(2026, 11, 30))
    save(fig, 'Calibration Coverage', out('s51_metadata_coverage'))

    # ---------------- section 5: det_bias_flags vs PWV
    bi = C.step_labels(D['detcols']).index('det_bias_flags')
    fig, axs = plt.subplots(1, 2, figsize=(18, 6))
    for axx, fl in zip(axs, ('mf', 'uhf')):
        p = np.array([(r['pwv'], 100 * (r['nd'][bi - 1] - r['nd'][bi]) / r['nd'][bi - 1]) for r in A
                      if r['era'] == 'aso' and C.FLAV_OF[r['b']] == fl and r['pwv'] is not None and r['nd'][bi - 1] > 0])
        axx.scatter(p[:, 0], p[:, 1], s=2, alpha=0.08, color=STYLE['scatter'])
        edges = np.array([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5, 7])
        mid = 0.5 * (edges[1:] + edges[:-1])
        med = [np.median(p[(p[:, 0] >= a) & (p[:, 0] < b), 1]) if np.any((p[:, 0] >= a) & (p[:, 0] < b)) else np.nan
               for a, b in zip(edges[:-1], edges[1:])]
        mean = [np.mean(p[(p[:, 0] >= a) & (p[:, 0] < b), 1]) if np.any((p[:, 0] >= a) & (p[:, 0] < b)) else np.nan
                for a, b in zip(edges[:-1], edges[1:])]
        axx.plot(mid, med, 'o-', color=STYLE['line'], lw=2, label='binned median')
        axx.plot(mid, mean, 's--', color='black', lw=1.5, label='binned mean')
        axx.set_xlim(0, 7)
        axx.set_ylim(0, 100)
        axx.axvline(C.DRY_PWV, color='0.3', ls='--', lw=1, label=f'{C.DRY_PWV:g} mm cut (SAT wiki 2.1b)')
        axx.set_xlabel('APEX PWV, zenith [mm]')
        axx.set_ylabel('det_bias_flags cut (% of dets reaching the step)')
        axx.set_title(f'{fl.upper()}, ASO groups', fontweight='bold')
        axx.grid(True, alpha=0.3, ls=':')
        axx.legend()
    save(fig, 'Bias-range Cut vs PWV', out('s52_det_bias_vs_pwv'),
         'det_bias_flags cuts detectors whose rfrac is outside 0.2-0.8 (lat_cfg_261119.yaml); per archived group.')

    # ---------------- section 5: i4 (mv14, mv32) noise and i3 ws1 (mv20) detector count by month
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 6))
    for t, w, name, col in (('i4', 'ws0', 'i4 ws0 (mv14)', 'C3'), ('i4', 'ws1', 'i4 ws1 (mv32)', 'C1'),
                            ('i4', 'ws2', 'i4 ws2 (mv49)', 'C2')):
        pts = sorted((r['t'], r['wn'] * C.TO_AW) for r in A if r['tube'] == t and r['w'] == w and r['b'] == 'f090'
                     and r['wn'] and r['nf'] > 10)
        a1.scatter([C.ts2dt(x) for x, _ in pts], [v for _, v in pts], s=3, alpha=0.2, color=col)
        wx, wy = weekly(pts, np.median)
        a1.plot(wx, wy, '-', color=col, lw=2, label=f'{name} weekly median')
    decorate(a1)
    a1.set_yscale('log')
    finish(a1, 'i4 f090 white noise per group', 'median white noise (aW/√Hz, relcal-pW)', 'upper left')
    for t, w, name, col in (('i3', 'ws1', 'i3 ws1 (mv20)', 'C0'), ('i3', 'ws0', 'i3 ws0 (mv13)', 'C7'),
                            ('i4', 'ws0', 'i4 ws0 (mv14)', 'C3')):
        pts = sorted((r['t'], r['n0']) for r in A if r['tube'] == t and r['w'] == w and r['b'] == 'f090')
        a2.scatter([C.ts2dt(x) for x, _ in pts], [v for _, v in pts], s=4, alpha=0.3, color=col, label=name)
    decorate(a2)
    finish(a2, 'starting detectors per f090 group', 'detectors at the first pipeline step', 'lower left')
    save(fig, 'i3 and i4 UFMs', out('s53_ufm_issues'))

    # ---------------- section 5: stored vs robust array noise, and near-zero-noise detectors
    AS = collections.defaultdict(float)
    for r in G:
        if r['b'] == 'f090' and r['an'] and r['an'] > 0:
            AS[r['scan']] += 1 / (r['an'] / np.sqrt(2) * C.TO_AW) ** 2
    fig, axx = plt.subplots(figsize=(18, 6))
    for d, lab, col in ((AR['f090'], 'robust: groups at their median noise, near-zero-noise groups left out (page)', STYLE['line']),
                        (AS, 'stored array_noise: 1/sqrt(sum 1/wn^2) over detectors', 'C3')):
        pts = sorted((scan_t[s], 1 / np.sqrt(v)) for s, v in d.items())
        wx, wy = weekly(pts, np.median)
        axx.plot(wx, wy, 'o-', ms=3, color=col, label=lab)
    decorate(axx)
    finish(axx, 'f090 array NET-equivalent per scan, weekly median', 'aW·√s (relcal-pW)', 'upper right', fs=10)
    save(fig, 'Array Noise Definitions', out('s54_array_noise_outliers'))
    weather_figures(D, args.out)


def weather_figures(D, out):
    """Losses, cuts and noise against line-of-sight PWV, ISO post-alignment vs ASO (numbers: pwv_bins in the
    summary JSON, same function)."""
    rows = D['rows']
    edges = np.array(C.PWV_LOS_BINS, float)
    mid = np.sqrt(np.maximum(edges[:-1], 0.25) * edges[1:])
    mid[0] = 0.25
    stats = {(e, b): C.pwv_bin_stats([r for r in rows if r['era'] == e and r['b'] == b], C.PWV_LOS_BINS, 'pwv_los')
             for e in ('iso_post', 'aso') for b in C.BANDS}
    ls = {'iso_post': ('--', 's', 'ISO 2025'), 'aso': ('-', 'o', 'ASO 2026')}
    curves = [('reached', 'archive share', 'C2'), ('kept', 'detectors kept (of starting)', 'C0'),
              ('det_bias_flags', 'cut: det_bias_flags', 'C3'), ('glitches', 'cut: glitches', 'C4'),
              ('detcal_nan_cuts', 'cut: detcal_nan_cuts', 'C5'), ('flagged', 'flagged samples', 'C7')]
    fig, ax = grid(C.BANDS)
    for b in C.BANDS:
        for e in ('iso_post', 'aso'):
            st = stats[(e, b)]
            if not any(d['groups'] for d in st):
                continue
            for k, lab, col in curves:
                y = [(d.get(k) if k in ('reached', 'kept', 'flagged') else d.get('cut', {}).get(k))
                     if d['groups'] >= 30 else None for d in st]
                y = [np.nan if v is None else v for v in y]
                ax[b].plot(mid, y, ls=ls[e][0], marker=ls[e][1], color=col, ms=4, lw=1.5,
                           label=f'{lab} ({ls[e][2]})' if b == C.BANDS[0] or e == 'aso' else None)
        n = [d['groups'] for d in stats[('aso', b)]]
        for x, k in zip(mid, n):
            if k:
                ax[b].text(x, 101, f'{k}', ha='center', va='bottom', fontsize=7, color='0.4')
        ax[b].set_xscale('log')
        ax[b].set_xticks([0.25, 0.5, 1, 2, 4, 8])
        ax[b].set_xticklabels(['<0.5', '0.5', '1', '2', '4', '8'])
        ax[b].set_ylim(0, 108)
        ax[b].set_xlabel('PWV / sin(el) [mm]')
        ax[b].set_ylabel('%')
        ax[b].set_title(b, fontsize=13, fontweight='bold')
        ax[b].grid(True, alpha=0.3, ls=':')
        ax[b].legend(fontsize=7, loc='center left')
    save(fig, 'Losses and Cuts vs PWV', f'{out}/lat_s55_losses_vs_pwv_{C.VERSION}.png',
         'Per line-of-sight PWV bin (APEX PWV / sin(el)): archive share, detectors kept (final / starting of archived '
         'groups), the main cut steps (% of starting) and flagged samples. Dashed: ISO 2025; solid: ASO 2026. '
         'Numbers above: ASO groups per bin; bins with < 30 groups not drawn.')

    fig, ax = grid(C.BANDS)
    for b in C.BANDS:
        for e, col in (('iso_post', '0.55'), ('aso', STYLE['scatter'])):
            p = np.array([(r['pwv_los'], r['wn'] / np.sqrt(2) * C.TO_AW) for r in rows
                          if r['era'] == e and r['b'] == b and r['ok'] and r['nf'] > 10 and r['wn'] and r['wn'] > 0
                          and r['pwv_los'] is not None])
            if not len(p):
                continue
            ax[b].scatter(p[:, 0], p[:, 1], s=2, alpha=0.08, color=col)
            st = stats[(e, b)]
            y = [d.get('net_med') if d['groups'] >= 30 else None for d in st]
            ax[b].plot(mid, [np.nan if v is None else v for v in y], ls[e][0] + ls[e][1], color='k' if e == 'aso' else '0.4',
                       lw=2, ms=5, label=f'{ls[e][2]} binned median')
        ax[b].set_xscale('log')
        ax[b].set_xlim(0.2, 10)
        ax[b].set_xticks([0.25, 0.5, 1, 2, 4, 8])
        ax[b].set_xticklabels(['0.25', '0.5', '1', '2', '4', '8'])
        robust_ylim(ax[b], [r['wn'] / np.sqrt(2) * C.TO_AW for r in rows if r['b'] == b and r['ok'] and r['nf'] > 10
                            and r['wn'] and r['wn'] > 0], 0.97)
        ax[b].set_xlabel('PWV / sin(el) [mm]')
        ax[b].set_ylabel('NET-equivalent (aW·√s, relcal-pW)')
        ax[b].set_title(b, fontsize=13, fontweight='bold')
        ax[b].grid(True, alpha=0.3, ls=':')
        ax[b].legend(fontsize=8, loc='upper left')
    save(fig, 'Noise vs PWV', f'{out}/lat_s56_net_vs_pwv_{C.VERSION}.png',
         'Group-median NET-equivalent against line-of-sight APEX PWV; grey: ISO 2025, green: ASO 2026, with binned medians. '
         'ISO and ASO are on different relcal segments.')

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 5), gridspec_kw=dict(width_ratios=[3, 1]))
    info = D['info']
    obs = sorted((info[o][0], p) for o, p in D['pwv'].items())
    a1.scatter([C.ts2dt(t) for t, _ in obs], [v for _, v in obs], s=2, alpha=0.2, color='C0')
    wx, wy = weekly(obs, np.median)
    a1.plot(wx, wy, 'o-', color='C0', ms=3, lw=1.5, label='weekly median')
    a1.axhline(C.DRY_PWV, color='0.3', ls='--', lw=1, label=f'{C.DRY_PWV:g} mm cut (SAT wiki 2.1b)')
    decorate(a1)
    a1.set_yscale('log')
    finish(a1, 'APEX PWV per tube-obs', 'APEX PWV, zenith [mm]', 'upper left')
    for e, col in (('iso_post', '0.5'), ('aso', 'C0')):
        v = [p for o, p in D['pwv'].items() if C.era_of(info[o][0]) == e]
        a2.hist(v, bins=np.logspace(-1, 1.3, 40), histtype='step', lw=2, color=col, density=True,
                label=f'{ls[e][2]} (median {np.median(v):.2f} mm, {100 * np.mean(np.array(v) < C.DRY_PWV):.0f}% < 2 mm)')
    a2.axvline(C.DRY_PWV, color='0.3', ls='--', lw=1)
    a2.set_xscale('log')
    a2.set_xlabel('APEX PWV, zenith [mm]')
    a2.legend(fontsize=9)
    a2.set_title('distribution', fontweight='bold')
    save(fig, 'Weather', f'{out}/lat_s57_pwv_{C.VERSION}.png',
         f'APEX PWV ({C.APEX}), median over each tube-obs, as in the SAT reports; one point per tube-obs.')

if __name__ == '__main__':
    main()
