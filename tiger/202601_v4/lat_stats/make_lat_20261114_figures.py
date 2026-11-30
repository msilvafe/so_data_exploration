"""Figures for the LAT lat_20261114 Confluence pages, in the SAT v4 page's style.

Plot style follows generate_yield_and_efficiency_plots.py (combined_platforms_*)
and the monthly retention / detector-hours script used for the Oct 2026 SAT
Data Summary: one panel per band, per-observation scatter + weekly line +
dashed average, red/orange or orange/green benchmark lines, the same fonts,
date axis, grid and legends. The LAT gets its own colour (green).

Reads only the cuts-and-stats sqlite DB, the LAT obsdb, the obs list and the
preprocessing errlog (light I/O). Writes PNGs to
    <cuts_and_stats>/lat_20261114/analysis/figures/

LAT definitions (as on the data-summary page):
  * scan        tube-obs whose start times fall within 5 min of each other
                (an LAT obs_id is one tube; a scan plays the SAT observation's role)
  * yield       per scan, sum over tubes/wafers of uncut dets (wafers with
                <= 10 excluded) / designed (MF 10,320, UHF 5,160)
  * NET         per-group median T white noise / sqrt(2), uK rt s
  * array NET   per scan, 1/sqrt(sum 1/array_noise_group^2) / sqrt(2)
  * map eff     sum det-seconds into the map in the week / (designed x 168 h)
  * depth       sqrt(8 pi f_sky / W) (10800/pi), W = N yield 0.2 week / NET^2,
                f_sky = 0.4; baseline at yield 0.7, goal at 0.8
  * retention   monthly retained / acquired detector-hours, acquired =
                starting dets x duration, retained = valid samples / f_samp

Usage:  python make_lat_20261114_figures.py [--out DIR]
"""
import argparse
import collections
import datetime as dt
import os
import re
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

BASE = '/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data'
DB = f'{BASE}/cuts_and_stats/lat_20261114/databases/cuts_stats_lat_20261114.sqlite'
ERRLOG = f'{BASE}/preprocessing/lat_20261114/errlog.txt'
LOADED = f'{BASE}/cuts_and_stats/lat_20261114/databases/loaded_dets_lat.sqlite'   # loaded_dets_lat.py output
ODB = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata/lat/lat_obsdb_240911m_local.sqlite'
OBSLIST = '/home/ms3067/repos/iso-lat/quack/preprocessing/obslist_20261114.txt'
OUT = f'{BASE}/cuts_and_stats/lat_20261114/analysis/figures'
VERSION = 'lat_20261114'
TEL = 'lat'

FS = 200.0
WEEK = 7 * 86400.0
BANDS = ['f090', 'f150', 'f220', 'f280']
NDES = {'f090': 10320, 'f150': 10320, 'f220': 5160, 'f280': 5160}
FLAV = {'mf': ['f090', 'f150'], 'uhf': ['f220', 'f280']}
# bolocalc V3r6 LAT sensitivity.txt: Detector / Array NET_CMB [uK rt s]
NET = {'f090': (361.0, 254.2), 'f150': (352.4, 278.4),
       'f220': (724.4, 614.7), 'f280': (1804.0, 1563.5)}
ANET = {'f090': (4.62, 3.13), 'f150': (4.15, 3.08),
        'f220': (12.28, 9.78), 'f280': (30.00, 24.32)}
# LAT team benchmarks (LAT Commissioning Review, June 2025): slide 19 table for the v3r7 expected per-detector NET
# and the v3r0 array baseline; v3r0 array goal read off the NET-vs-PWV plots on slides 26-29.
# The slide-19 "expected" values are bolocalc V3r7_Baseline LAT (sensitivity.txt, Detector NET_CMB);
# the goal is V3r7_Goal LAT from the same repo (bolocalc-so-model/V3r7/V3r7_Goal/LAT/{MF,UHF}).
NET_LAT = {'f090': 314.7, 'f150': 404.5, 'f220': 918.6, 'f280': 2077.1}
NET_LAT_GOAL = {'f090': 209.3, 'f150': 273.8, 'f220': 612.7, 'f280': 1533.2}
ANET_LAT = {'f090': (5.37, 3.74), 'f150': (6.74, 4.25), 'f220': (15.00, 11.5), 'f280': (35.88, 26.8)}
FSKY, OBS_EFF = 0.4, 0.2
STYLE = {'scatter': '#2ca02c', 'line': 'darkgreen'}   # SAT: satp1 blue, satp2 purple, satp3 orange
NOISE_YLIM_QUANTILE = 0.845                           # same rule as the SAT plots; weekly
                                                      # values are also kept in range (LAT f150 sits
                                                      # far above f090, so the pooled MF cap clipped it)
BAND_GROUP = {'f090': 'MF', 'f150': 'MF', 'f220': 'UHF', 'f280': 'UHF'}


def utc(*a):
    return dt.datetime(*a, tzinfo=dt.timezone.utc)


def ts2dt(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc)


def week_start(t):
    d = ts2dt(t)
    d = d - dt.timedelta(days=d.weekday())
    return utc(d.year, d.month, d.day)


def day_start(t):
    d = ts2dt(t)
    return utc(d.year, d.month, d.day)


def month_start(t):
    d = ts2dt(t)
    return utc(d.year, d.month, 1)


def depth(net, yld, n):
    w = n * yld * OBS_EFF * WEEK / net ** 2
    return np.sqrt(8 * np.pi * FSKY / w) * (10800 / np.pi)


# ---------------------------------------------------------------- style helpers (SAT)
def combined_grid():
    fig, axes = plt.subplots(1, len(BANDS), figsize=(10 * len(BANDS), 6), squeeze=False)
    return fig, list(axes[0])


def finish_ax(ax, band, xlabel, ylabel, legend_loc='best', legend_fs=9):
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(band.lower(), fontsize=14, fontweight='bold')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.set_axisbelow(True)
    ax.legend(loc=legend_loc, fontsize=legend_fs)


def unify_xlim(axes, times):
    ts = [t for t in times if t is not None]
    if not ts:
        return
    lo, hi = min(ts), max(ts)
    pad = (hi - lo) * 0.02
    for ax in axes:
        ax.set_xlim(lo - pad, hi + pad)


def apply_grouped_ylims(axes, values_by_band, must_by_band, q=NOISE_YLIM_QUANTILE):
    pooled = collections.defaultdict(list)
    for b in BANDS:
        pooled[BAND_GROUP[b]].extend(values_by_band.get(b, []))
    caps = {}
    for grp, vals in pooled.items():
        arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
        if arr.size:
            caps[grp] = (float(np.quantile(arr, 1 - q)), float(np.quantile(arr, q)))
    for ax, b in zip(axes, BANDS):
        lo, hi = caps[BAND_GROUP[b]]
        extra = [v for v in must_by_band.get(b, ()) if np.isfinite(v)]
        if extra:
            hi, lo = max(hi, max(extra)), min(lo, min(extra))
        pad = 0.08 * (hi - lo)
        ax.set_ylim(max(0.0, lo - pad), hi + pad)


def save(fig, title, path, formula=None):
    fig.suptitle(f'{title}: {TEL} - {VERSION}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if formula:
        fig.text(0.5, -0.04, formula, ha='center', va='top', fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'✓ Created: {path}')


# ---------------------------------------------------------------- data
def load():
    ids = [l.strip() for l in open(OBSLIST) if l.strip()]
    odb = sqlite3.connect(f'file:{ODB}?mode=ro', uri=True)
    info = {r[0]: r[1:] for r in odb.execute(
        'select obs_id,start_time,stop_time,tube_flavor,wafer_slots_list from obs')}
    ids = [o for o in ids if o in info]
    scan_of, sc, s0 = {}, -1, -1e18
    for o in sorted(ids, key=lambda o: info[o][0]):
        if info[o][0] - s0 > 300:
            sc += 1
            s0 = info[o][0]
        scan_of[o] = sc

    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    cols = [r[1] for r in con.execute('PRAGMA table_info(obs)')]
    fin = sorted((int(m.group(1)), c) for c in cols
                 for m in [re.match(r'^det_(\d+)_.+_ndets$', c)] if m)[-1][1]
    flags = ['smurfgaps', 'acu_drops', 'turnaround_flags', 'source_flags',
             'jumps_2pi', 'jumps_slow', 'glitches']
    rows = []
    for r in con.execute(
            f'select obs_id,wafer,band,success,total_samples,det_0_starting_ndets,{fin},'
            'noise_T_white_noise_q50,noise_T_array_noise,' + ','.join(flags) + ' from obs'):
        o, w, b, ok, ts, n0, nf, wn, an = r[:9]
        if o not in info:
            continue
        rows.append(dict(o=o, w=w, b=b, ok=bool(ok) and (ts or 0) > 0, ts=ts or 0,
                         n0=n0 or 0, nf=nf or 0, wn=wn, an=an,
                         fl=sum(x or 0 for x in r[9:]),
                         t=info[o][0], dur=info[o][1] - info[o][0], scan=scan_of[o]))
    return ids, info, rows


def union_seconds(iv):
    tot, cs, ce = 0.0, None, None
    for s, e in sorted(iv):
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + (ce - cs if cs is not None else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--start', default=None, help='keep observations starting on/after this UTC date (YYYY-MM-DD)')
    ap.add_argument('--benchmarks', choices=['v3r6', 'lat'], default='v3r6',
                    help="v3r6: bolocalc V3r6 baseline/goal; lat: the LAT team's v3r7 expected / v3r0 array lines")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ids, info, rows = load()
    if args.start:
        t_start = dt.datetime.strptime(args.start, '%Y-%m-%d').replace(tzinfo=dt.timezone.utc).timestamp()
        ids = [o for o in ids if info[o][0] >= t_start]
        rows = [r for r in rows if r['t'] >= t_start]
    A = [r for r in rows if r['ok']]

    scan_t = {}
    for r in A:
        scan_t[r['scan']] = min(scan_t.get(r['scan'], 1e18), r['t'])

    # per-scan yield, per-scan array NET, per-group NET, weekly det-seconds
    yld = {b: collections.defaultdict(float) for b in BANDS}
    ainv = {b: collections.defaultdict(float) for b in BANDS}
    netg = {b: [] for b in BANDS}
    detsec = {b: collections.defaultdict(float) for b in BANDS}
    for r in A:
        if r['nf'] <= 10:
            continue
        b = r['b']
        yld[b][r['scan']] += r['nf']
        detsec[b][week_start(r['t'])] += r['ts'] / FS
        if r['wn'] and r['wn'] > 0:
            netg[b].append((r['t'], r['wn'] / np.sqrt(2) * 1e6))
        if r['an'] and r['an'] > 0:
            ainv[b][r['scan']] += 1 / (r['an'] / np.sqrt(2) * 1e6) ** 2

    # ---------------- 1. detector yield
    fig, axes = combined_grid()
    times, wk_yield, avg_yield = [], {}, {}
    for ax, b in zip(axes, BANDS):
        pts = sorted((scan_t[s], n / NDES[b]) for s, n in yld[b].items())
        x = [ts2dt(t) for t, _ in pts]
        y = [v for _, v in pts]
        wk = collections.defaultdict(list)
        for t, v in pts:
            wk[week_start(t)].append(v)
        wx = sorted(wk)
        wy = [np.mean(wk[k]) for k in wx]
        wk_yield[b] = dict(zip(wx, wy))
        avg = float(np.mean(y))
        avg_yield[b] = avg
        times += wx
        ax.scatter(x, y, s=20, alpha=0.3, color=STYLE['scatter'], label=f'{TEL.upper()} per-scan')
        ax.plot(wx, wy, 'o-', linewidth=2, markersize=8, color=STYLE['line'],
                label=f'{TEL.upper()} weekly average')
        ax.axhline(avg, color=STYLE['line'], linestyle='--', linewidth=2, alpha=0.6,
                   label=f'{TEL.upper()} average ({avg:.2f})')
        ax.axhline(0.7, color='red', linestyle='--', linewidth=2, label='Baseline (0.7)')
        ax.axhline(0.8, color='orange', linestyle='--', linewidth=2, label='Goal (0.8)')
        ax.set_ylim([0, 1.0])
        finish_ax(ax, b, 'Observation Time', f'Detector Yield (uncut detectors / {NDES[b]:,})',
                  legend_loc='lower right')
    unify_xlim(axes, times)
    save(fig, 'Detector Yield', f'{args.out}/lat_detector_yield_{VERSION}.png',
         r'Detector Yield $=\;\dfrac{N_{\mathrm{dets\ uncut\ after\ preprocessing,\ summed\ over\ tubes\ in\ a\ scan}}}'
         r'{10320\ \mathrm{(MF)}\ /\ 5160\ \mathrm{(UHF)\ designed\ per\ band}}$   '
         r'(wafers with $\leq$10 uncut dets excluded)')

    # ---------------- 2. observing efficiency (3 curves, as on the SAT page)
    weeks = []
    w = week_start(t_start if args.start else utc(2025, 1, 30).timestamp())
    while w < utc(2025, 12, 13):
        weeks.append(w)
        w += dt.timedelta(days=7)
    flagfrac = {b: collections.defaultdict(lambda: [0.0, 0.0]) for b in BANDS}
    good_obs = {b: set() for b in BANDS}
    for r in A:
        if r['nf'] > 10:
            good_obs[r['b']].add(r['o'])
            ff = flagfrac[r['b']][week_start(r['t'])]
            ff[0] += r['fl']
            ff[1] += r['fl'] + r['ts']
    fig, axes = combined_grid()
    curves = [('o', '-', 'All CMB Observations'),
              ('s', '--', '+ archived & $N_{\\mathrm{dets}}$/wafer > 10'),
              ('^', ':', '+ excluding flagged samples')]
    for ax, b in zip(axes, BANDS):
        iv_all = collections.defaultdict(list)
        iv_good = collections.defaultdict(list)
        for o in ids:
            if b not in FLAV[info[o][2]]:
                continue
            k = week_start(info[o][0])
            iv_all[k].append((info[o][0], info[o][1]))
            if o in good_obs[b]:
                iv_good[k].append((info[o][0], info[o][1]))
        c1 = np.array([100 * union_seconds(iv_all.get(k, [])) / WEEK for k in weeks])
        c2 = np.array([100 * union_seconds(iv_good.get(k, [])) / WEEK for k in weeks])
        fr = np.array([flagfrac[b][k][0] / flagfrac[b][k][1] if flagfrac[b][k][1] else 0.0
                       for k in weeks])
        c3 = c2 * (1 - fr)
        for (mk, ls, lab), c in zip(curves, (c1, c2, c3)):
            ax.plot(weeks, c, marker=mk, linestyle=ls, color=STYLE['line'], linewidth=2,
                    markersize=7, alpha=0.85, label=f'{TEL.upper()}: {lab} ({c.mean():.1f}%)')
        ax.axhline(20, color='black', linestyle=':', linewidth=2, label='20% Benchmark')
        finish_ax(ax, b, 'Time', 'Observing Efficiency (%)', legend_loc='upper left', legend_fs=8)
    unify_xlim(axes, weeks)
    save(fig, 'Observing Efficiency', f'{args.out}/lat_observing_efficiency_{VERSION}.png',
         r'Observing Efficiency $=\;\dfrac{\sum \mathrm{CMB\ observation\ hours\ in\ week}}'
         r'{\mathrm{calendar\ hours\ in\ week}}\times100\%$   (no PWV filter: the LAT obsdb has no PWV)')

    # ---------------- 3. mapping efficiency
    fig, axes = combined_grid()
    times = []
    for ax, b in zip(axes, BANDS):
        wx = sorted(detsec[b])
        wy = [100 * detsec[b][k] / (NDES[b] * WEEK) for k in wx]
        avg = float(np.mean(wy))
        times += wx
        ax.plot(wx, wy, 'o-', linewidth=2, markersize=8, color=STYLE['line'],
                label=f'{TEL.upper()} weekly mapping efficiency')
        ax.axhline(avg, color=STYLE['line'], linestyle='--', linewidth=2, alpha=0.6,
                   label=f'{TEL.upper()} average ({avg:.2f}%)')
        ax.axhline(14, color='red', linestyle='--', linewidth=2, label='Baseline (0.7×0.2 = 14%)')
        ax.axhline(16, color='orange', linestyle='--', linewidth=2, label='Goal (0.8×0.2 = 16%)')
        finish_ax(ax, b, 'Week Starting', 'Mapping Efficiency (%)')
    unify_xlim(axes, times)
    save(fig, 'Mapping Efficiency', f'{args.out}/lat_mapping_efficiency_{VERSION}.png',
         r'Mapping Efficiency $=\;\dfrac{\sum \mathrm{detector\ seconds\ into\ map\ in\ week}}'
         r'{N_{\mathrm{designed}} \times \mathrm{calendar\ seconds\ in\ week}}\times100\%$   '
         r'(average over weeks with archived data)')

    # ---------------- 3b. preprocessing efficiency (denominator: detectors get_meta loads x duration)
    idset = set(ids)
    arch = {(r['o'], r['w'], r['b']) for r in A}
    lcon = sqlite3.connect(f'file:{LOADED}?mode=ro', uri=True)
    ld_all = {b: collections.defaultdict(float) for b in BANDS}
    ld_arch = {b: collections.defaultdict(float) for b in BANDS}
    for o, wf, b, n, d in lcon.execute('select obs_id,wafer,band,n_dets_loaded,duration from loaded'):
        if o not in idset or b not in ld_all:
            continue
        k = week_start(info[o][0])
        ld_all[b][k] += n * d
        if (o, wf, b) in arch:
            ld_arch[b][k] += n * d
    fig, axes = combined_grid()
    times = []
    for ax, b in zip(axes, BANDS):
        wx = sorted(k for k in ld_all[b] if ld_all[b][k] > 0)
        num = np.array([detsec[b].get(k, 0.0) for k in wx])
        den_all = np.array([ld_all[b][k] for k in wx])
        den_arch = np.array([ld_arch[b][k] for k in wx])
        tot_all = 100 * num.sum() / den_all.sum()
        tot_arch = 100 * num.sum() / den_arch.sum()
        times += wx
        ax.plot(wx, 100 * num / den_all, 'o-', linewidth=2, markersize=8, color=STYLE['line'],
                label=f'{TEL.upper()} all groups (whole window {tot_all:.1f}%)')
        ok = den_arch > 0
        ax.plot(np.array(wx)[ok], 100 * num[ok] / den_arch[ok], 's--', linewidth=2, markersize=7,
                color=STYLE['line'], alpha=0.55, markerfacecolor='none',
                label=f'{TEL.upper()} archived groups only ({tot_arch:.1f}%)')
        ax.set_ylim(0, 100)
        finish_ax(ax, b, 'Week Starting', 'Preprocessing Efficiency (%)', legend_loc='lower left')
        print(f'  preprocessing efficiency {b}: all groups {tot_all:.1f}%, archived only {tot_arch:.1f}%')
    unify_xlim(axes, times)
    save(fig, 'Preprocessing Efficiency', f'{args.out}/lat_preprocessing_efficiency_{VERSION}.png',
         r'Preprocessing Efficiency $=\;\dfrac{\sum \mathrm{detector\ seconds\ into\ map\ in\ week}}'
         r'{\sum_{\mathrm{groups}} N_{\mathrm{dets\ get\_meta\ loads}} \times \mathrm{obs\ duration}}\times100\%$   '
         r'(all groups: lost groups count in the denominator)')

    # ---------------- 4. per-detector NET (white noise)
    fig, axes = combined_grid()
    times, vals, must, wk_net, avg_net = [], {}, {}, {}, {}
    for ax, b in zip(axes, BANDS):
        pts = sorted(netg[b])
        x = [ts2dt(t) for t, _ in pts]
        y = [v for _, v in pts]
        wk = collections.defaultdict(list)
        for t, v in pts:
            wk[week_start(t)].append(v)
        wx = sorted(wk)
        wy = [np.mean(wk[k]) for k in wx]
        wk_net[b] = dict(zip(wx, wy))
        avg = float(np.mean(y))
        avg_net[b] = avg
        times += wx
        ax.scatter(x, y, s=20, alpha=0.3, color=STYLE['scatter'],
                   label=f'{TEL.upper()} per-group median')
        ax.plot(wx, wy, 'o-', linewidth=2, markersize=8, color=STYLE['line'],
                label=f'{TEL.upper()} weekly average')
        ax.axhline(avg, color=STYLE['line'], linestyle='--', linewidth=2, alpha=0.6,
                   label=f'{TEL.upper()} average ({avg:.1f} uK·√s)')
        if args.benchmarks == 'lat':
            ax.axhline(NET_LAT[b], color='orange', linestyle='--', linewidth=2,
                       label=f'v3r7 baseline = review expected ({NET_LAT[b]:.1f} uK·√s)')
            ax.axhline(NET_LAT_GOAL[b], color='green', linestyle='--', linewidth=2,
                       label=f'v3r7 goal ({NET_LAT_GOAL[b]:.1f} uK·√s)')
            vals[b], must[b] = y, [avg, NET_LAT[b], NET_LAT_GOAL[b], *wy]
        else:
            ax.axhline(NET[b][0], color='orange', linestyle='--', linewidth=2,
                       label=f'Baseline ({NET[b][0]:.0f} uK·√s)')
            ax.axhline(NET[b][1], color='green', linestyle='--', linewidth=2,
                       label=f'Goal ({NET[b][1]:.0f} uK·√s)')
            vals[b], must[b] = y, [avg, *NET[b], *wy]
        finish_ax(ax, b, 'Observation Time', 'White Noise (uK·√s)')
    apply_grouped_ylims(axes, vals, must)
    unify_xlim(axes, times)
    save(fig, 'Median White Noise', f'{args.out}/lat_white_noise_{VERSION}.png')

    # ---------------- 5. array NET
    fig, axes = combined_grid()
    times, vals, must = [], {}, {}
    for ax, b in zip(axes, BANDS):
        pts = sorted((scan_t[s], 1 / np.sqrt(v)) for s, v in ainv[b].items())
        x = [ts2dt(t) for t, _ in pts]
        y = [v for _, v in pts]
        wk = collections.defaultdict(list)
        for t, v in pts:
            wk[week_start(t)].append(v)
        wx = sorted(wk)
        wy = [np.median(wk[k]) for k in wx]
        med = float(np.median(y))
        times += wx
        ax.scatter(x, y, s=20, alpha=0.3, color=STYLE['scatter'],
                   label=f'{TEL.upper()} per-scan array NET')
        ax.plot(wx, wy, 'o-', linewidth=2, markersize=8, color=STYLE['line'],
                label=f'{TEL.upper()} weekly median')
        ax.axhline(med, color=STYLE['line'], linestyle='--', linewidth=2, alpha=0.6,
                   label=f'{TEL.upper()} median ({med:.2f} uK·√s)')
        an_b, tag = (ANET_LAT[b], 'v3r0') if args.benchmarks == 'lat' else (ANET[b], 'V3r6')
        ax.axhline(an_b[0], color='orange', linestyle='--', linewidth=2,
                   label=f'Baseline ({tag}, {an_b[0]:.2f} uK·√s)')
        ax.axhline(an_b[1], color='green', linestyle='--', linewidth=2,
                   label=f'Goal ({tag}, {an_b[1]:.2f} uK·√s)')
        vals[b], must[b] = y, [med, *an_b, *wy]
        finish_ax(ax, b, 'Observation Time', 'Array NET (uK·√s)')
    apply_grouped_ylims(axes, vals, must)
    unify_xlim(axes, times)
    save(fig, 'Array NET', f'{args.out}/lat_array_net_{VERSION}.png')

    # ---------------- 6. map depth
    dnet = {b: collections.defaultdict(list) for b in BANDS}
    for b in BANDS:
        for t, v in netg[b]:
            dnet[b][day_start(t)].append(v)
    dyld = {b: collections.defaultdict(list) for b in BANDS}
    for b in BANDS:
        for s, n in yld[b].items():
            dyld[b][day_start(scan_t[s])].append(n / NDES[b])
    fig, axes = combined_grid()
    times, vals, must = [], {}, {}
    for ax, b in zip(axes, BANDS):
        dx = sorted(set(dnet[b]) & set(dyld[b]))
        dy = [depth(np.mean(dnet[b][k]), np.mean(dyld[b][k]), NDES[b]) for k in dx]
        wx = sorted(set(wk_net[b]) & set(wk_yield[b]))
        wy = [depth(wk_net[b][k], wk_yield[b][k], NDES[b]) for k in wx]
        avg = float(depth(avg_net[b], avg_yield[b], NDES[b]))
        if args.benchmarks == 'lat':   # depth of the v3r0 array NET itself: W = 0.2 week / A^2
            base, goal = depth(ANET_LAT[b][0], 1, 1), depth(ANET_LAT[b][1], 1, 1)
        else:
            base, goal = depth(NET[b][0], 0.7, NDES[b]), depth(NET[b][1], 0.8, NDES[b])
        times += wx
        ax.scatter(dx, dy, s=20, alpha=0.3, color=STYLE['scatter'],
                   label=f'{TEL.upper()} daily average/√7')
        ax.plot(wx, wy, 'o-', linewidth=2, markersize=8, color=STYLE['line'],
                label=f'{TEL.upper()} weekly average')
        ax.axhline(avg, color=STYLE['line'], linestyle='--', linewidth=2, alpha=0.6,
                   label=f'{TEL.upper()} average ({avg:.2f} µK·arcmin)')
        ax.axhline(base, color='orange', linestyle='--', linewidth=2,
                   label=f'Baseline ({base:.2f} µK·arcmin)')
        ax.axhline(goal, color='green', linestyle='--', linewidth=2,
                   label=f'Goal ({goal:.2f} µK·arcmin)')
        vals[b], must[b] = dy + wy, [avg, base, goal, *wy]
        finish_ax(ax, b, 'Observation Time', 'Inferred Weekly Map Depth (µK·arcmin)')
    apply_grouped_ylims(axes, vals, must)
    unify_xlim(axes, times)
    save(fig, 'Weekly Map Depth', f'{args.out}/lat_map_depth_{VERSION}.png',
         r'Depth $=\sqrt{8\pi f_{\mathrm{sky}}/W}\cdot\frac{10800}{\pi}$,  '
         r'$W = N_{\mathrm{designed}}\cdot\mathrm{yield}\cdot0.2\cdot\mathrm{1\ week}/\mathrm{NET}^2$,  '
         r'$f_{\mathrm{sky}}=0.4$;  baseline at yield 0.7, goal at 0.8')

    # ---------------- 7/8. monthly data retention, detector-hours acquired and retained
    acq = {b: collections.defaultdict(float) for b in BANDS}
    ret = {b: collections.defaultdict(float) for b in BANDS}
    for r in rows:
        m = month_start(r['t'])
        acq[r['b']][m] += r['n0'] * r['dur'] / 3600.0
        ret[r['b']][m] += r['ts'] / FS / 3600.0
    fig, axes = combined_grid()
    times = []
    for ax, b in zip(axes, BANDS):
        months = [m for m in sorted(acq[b]) if acq[b][m] > 0]
        a = np.array([acq[b][m] for m in months])
        c = np.array([ret[b][m] for m in months])
        avg = 100 * c.sum() / a.sum()
        times += months
        ax.plot(months, 100 * c / a, 'o-', linewidth=2, markersize=8, color=STYLE['line'],
                label=f'{TEL.upper()} monthly data retention')
        ax.axhline(avg, color=STYLE['line'], linestyle='--', linewidth=2, alpha=0.6,
                   label=f'{TEL.upper()} average ({avg:.2f}%)')
        ax.set_ylim(0, 100)
        finish_ax(ax, b, 'Month Starting', 'Data Retention (%)')
        print(f'  retention {b}: acquired {a.sum():.0f} det-h, retained {c.sum():.0f} det-h, {avg:.2f}%')
    unify_xlim(axes, times)
    save(fig, 'Data Retention', f'{args.out}/lat_data_retention_{VERSION}.png',
         r'Data Retention $=\;\dfrac{\sum \mathrm{detector\ hours\ retained\ after\ preprocessing\ in\ month}}'
         r'{\sum \mathrm{detector\ hours\ acquired\ in\ month}}\times100\%$   '
         r'(groups that never reached the archive have no starting count and are left out)')

    fig, axes = combined_grid()
    for ax, b in zip(axes, BANDS):
        months = sorted(acq[b])
        a = np.array([acq[b][m] for m in months]) / 1e3
        c = np.array([ret[b].get(m, 0.0) for m in months]) / 1e3
        ax.plot(months, a, 's--', linewidth=2, markersize=7, color=STYLE['line'], alpha=0.55,
                markerfacecolor='none', label=f'{TEL.upper()} acquired (total {a.sum():.0f}k)')
        ax.plot(months, c, 'o-', linewidth=2, markersize=8, color=STYLE['line'],
                label=f'{TEL.upper()} retained (total {c.sum():.0f}k)')
        ax.set_ylim(bottom=0)
        finish_ax(ax, b, 'Month Starting', '10$^3$ Detector-Hours')
    unify_xlim(axes, times)
    save(fig, 'Detector-Hours Acquired and Retained', f'{args.out}/lat_detector_hours_{VERSION}.png',
         r'Acquired $=\;\sum N_{\mathrm{dets\ starting}} \times \mathrm{obs\ duration}$;    '
         r'Retained $=\;\sum \mathrm{valid\ detector\ samples}\;/\;f_{\mathrm{samp}}$  '
         r'(after detector cuts and sample flags)')

    # ---------------- 9. monthly attrition (no SAT counterpart; SAT idiom)
    exp_m = collections.Counter()
    for o in ids:
        st, sp, fl, ws = info[o]
        exp_m[month_start(st)] += len([x for x in ws.split(',') if x.strip()]) * len(FLAV[fl])
    arch_m = collections.Counter(month_start(r['t']) for r in A)
    cats = ['Archived', 'LoaderError: no abscal/relcal record',
            'All dets cut: relcal missing_factor', 'All dets cut: other step', 'Crashed']
    colors = ['#2ca02c', '#d62728', '#ff7f0e', '#9467bd', '#7f7f7f']
    lost = collections.defaultdict(collections.Counter)
    seen = set()
    for blk in re.split(r'(?m)^(?=\d+\.\d+, obs_)', open(ERRLOG).read())[1:]:
        h, rest = blk.split('\n', 1)
        p = h.split(', ')
        ws = re.findall(r"'(ws\d|f\d+)'", h)
        if len(ws) < 2 or p[1] not in info or (p[1], *ws) in seen:
            continue
        seen.add((p[1], *ws))
        if p[-1] == 'pipeline_step_error':
            c = cats[2] if rest.strip().split()[0] == 'calibrate' else cats[3]
        elif 'LoaderError' in rest:
            c = cats[1]
        else:
            c = cats[4]
        lost[month_start(info[p[1]][0])][c] += 1
    months = sorted(exp_m)
    fig, ax = plt.subplots(figsize=(14, 6))
    bottom = np.zeros(len(months))
    xs = np.arange(len(months))
    for i, c in enumerate(cats):
        v = np.array([arch_m[m] if i == 0 else lost[m][c] for m in months], float)
        ax.bar(xs, v, bottom=bottom, color=colors[i], width=0.75, label=c,
               edgecolor='white', linewidth=1)
        bottom += v
    for j, m in enumerate(months):
        ax.text(j, bottom[j], f'{100 * arch_m[m] / exp_m[m]:.0f}%', ha='center', va='bottom',
                fontsize=10, fontweight='bold')
    ax.set_xticks(xs)
    ax.set_xticklabels([m.strftime('%Y-%m') for m in months], rotation=45, ha='right')
    ax.set_xlabel('Month Starting', fontsize=12)
    ax.set_ylabel('Expected (obs, wafer, band) groups', fontsize=12)
    ax.grid(True, axis='y', alpha=0.3, linestyle=':')
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', fontsize=9)
    save(fig, 'Preprocessing Attrition by Month', f'{args.out}/lat_monthly_attrition_{VERSION}.png',
         'Expected = each tube-obs × its obsdb wafer_slots_list × the bands of its tube_flavor; '
         'outcome from the archive and errlog.txt; label = % archived')


if __name__ == '__main__':
    main()
