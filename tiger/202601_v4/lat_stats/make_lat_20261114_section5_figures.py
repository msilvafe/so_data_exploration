"""Figures for section 5 (anomalies) of the LAT lat_20261114 data-summary page.

One figure per anomaly, each meant to carry the subsection on its own:

  5.1  lat_s51_metadata_coverage_lat_20261114.png
       abscal / relcal coverage lanes over weekly expected groups by outcome
  5.2  lat_s52_acu_drops_onset_lat_20261114.png
       daily share of archived samples flagged by acu_drops, with the date the
       bookbinder started writing ACU flags (sotodlib PR 1457)
  5.3  lat_s53_mv14_retune_lat_20261114.png
       i4 ws0 (mv14) vs ws1/ws2 across the mv14 retunes: starting detectors,
       kept detectors / lost groups, and median white noise against the cut
  5.4  lat_s54_net_vs_pwv_lat_20261114.png
       per-group NET against APEX PWV/sin(el), coloured by ISO phase, with
       binned medians -- shows how much of the Phase 3 rise PWV explains
  5.5  lat_s55_f090_wafer_noise_lat_20261114.png
       f090 white noise per wafer in K_CMB (with the noise-cut window) and in
       pW, wafers ordered by abscal

Reads the stats DB, obsdb, errlog, abscal/relcal ManifestDbs, APEX PWV h5 files
and the f090 study's per-detector sample (dets.npz). Light I/O only.

Usage:  python make_lat_20261114_section5_figures.py [--out DIR] [--only 51,53,...]
"""
import argparse
import collections
import datetime as dt
import glob
import os
import re
import sqlite3

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

BASE = '/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data'
DB = f'{BASE}/cuts_and_stats/lat_20261114/databases/cuts_stats_lat_20261114.sqlite'
ERRLOG = f'{BASE}/preprocessing/lat_20261114/errlog.txt'
ODB = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata/lat/lat_obsdb_240911m_local.sqlite'
MAN = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata/lat/manifests'
PWV_GLOB = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata/ancil/pwv-apex/apex_pwv_*.h5'
OBSLIST = '/home/ms3067/repos/iso-lat/quack/preprocessing/obslist_20261114.txt'
DETS = '/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/lat_f090_noise_floor/dets.npz'
OUT = f'{BASE}/cuts_and_stats/lat_20261114/analysis/figures'
VERSION = 'lat_20261114'
FS = 200.0


def utc(*a):
    return dt.datetime(*a, tzinfo=dt.timezone.utc)


def ts2dt(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc)


T0, T1, TPOST = utc(2025, 1, 30), utc(2025, 12, 13), utc(2025, 9, 1)
PHASES = [('Phase 2', utc(2025, 7, 24), utc(2025, 10, 10), '#1f77b4'),
          ('Phase 1', utc(2025, 10, 10), utc(2025, 10, 24), '#ff7f0e'),
          ('Phase 3', utc(2025, 10, 24), utc(2025, 12, 13), '#d62728')]
MV14_RETUNES = [(utc(2025, 10, 22, 18, 19), '10-22 mv14'),
                (utc(2025, 10, 24, 17, 14), '10-24 all i4'),
                (utc(2025, 10, 30, 22, 36), '10-30 mv14')]
NOISE_LIM = {'f090': (250, 900), 'f150': (250, 900)}   # uK_CMB/rtHz


def style_ax(ax, title=None, xlabel=None, ylabel=None, date=True, legend='best', fs=9):
    if title:
        ax.set_title(title, fontsize=13, fontweight='bold')
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12)
    if date:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.set_axisbelow(True)
    if legend:
        ax.legend(loc=legend, fontsize=fs)


def save(fig, title, path, note=None):
    fig.suptitle(f'{title}: lat - {VERSION}', fontsize=15, fontweight='bold')
    plt.tight_layout()
    if note:
        fig.text(0.5, -0.02, note, ha='center', va='top', fontsize=10, wrap=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'✓ Created: {path}')


# ------------------------------------------------------------------ shared loaders
def load_info():
    ids = [l.strip() for l in open(OBSLIST) if l.strip()]
    odb = sqlite3.connect(f'file:{ODB}?mode=ro', uri=True)
    info = {r[0]: r[1:] for r in odb.execute(
        'select obs_id,start_time,stop_time,tube_flavor,wafer_slots_list,el_center from obs')}
    return [o for o in ids if o in info], info


def load_errlog(info):
    """(obs, ws, band) -> outcome category and failing step."""
    out = {}
    for blk in re.split(r'(?m)^(?=\d+\.\d+, obs_)', open(ERRLOG).read())[1:]:
        h, rest = blk.split('\n', 1)
        p = h.split(', ')
        ws = re.findall(r"'(ws\d|f\d+)'", h)
        if len(ws) < 2 or p[1] not in info or (p[1], *ws) in out:
            continue
        if p[-1] == 'pipeline_step_error':
            step = rest.strip().split()[0]
            cat = 'relcal' if step == 'calibrate' else 'cut'
        elif 'LoaderError' in rest:
            step, cat = 'metadata', 'loader'
        else:
            step, cat = 'crash', 'crash'
        out[(p[1], ws[0], ws[1])] = (cat, step)
    return out


# ------------------------------------------------------------------ 5.1
def fig_51(out):
    ids, info = load_info()
    err = load_errlog(info)
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    arch = {(o, w, b) for o, w, b in con.execute(
        'select obs_id,wafer,band from obs where success=1 and total_samples>0')}
    flav = {'mf': ['f090', 'f150'], 'uhf': ['f220', 'f280']}
    cats = [('archived', 'Archived', '#2ca02c'),
            ('loader', 'No abscal/relcal record (LoaderError)', '#d62728'),
            ('relcal', 'All dets cut: relcal missing_factor', '#ff7f0e'),
            ('cut', 'All dets cut: other step', '#9467bd'),
            ('crash', 'Crashed', '#7f7f7f')]
    wk = collections.defaultdict(collections.Counter)
    for o in ids:
        st, sp, fl, wsl, el = info[o]
        d = ts2dt(st)
        w = utc(d.year, d.month, d.day) - dt.timedelta(days=d.weekday())
        for ws in [x for x in wsl.split(',') if x.strip()]:
            for b in flav[fl]:
                k = (o, ws, b)
                wk[w]['archived' if k in arch else err.get(k, ('crash',))[0]] += 1
    weeks = sorted(wk)

    def segs(path):
        c = sqlite3.connect(f'file:{MAN}/{path}?mode=ro', uri=True)
        return [(ts2dt(max(a, T0.timestamp())), ts2dt(min(z, T1.timestamp())), n)
                for a, z, n in c.execute('select "obs:timestamp__lo","obs:timestamp__hi",dataset from map')
                if z > T0.timestamp() and a < T1.timestamp()]
    abscal = segs('abscal/lat_abscal_260519/db_local.sqlite')
    relcal = segs('relcal/lat_relcal_260909/db_local.sqlite')

    fig, (a0, a1) = plt.subplots(2, 1, figsize=(16, 8.5), sharex=True,
                                 gridspec_kw={'height_ratios': [1, 3.2]})
    for y, lab, sg, col in ((1, 'abscal\n260519', abscal, '#1f77b4'), (0, 'relcal\n260909', relcal, '#17becf')):
        for a, z, n in sg:
            a0.barh(y, z - a, left=a, height=0.6, color=col, edgecolor='white')
            if lab.startswith('abscal') and (z - a).days > 10:
                a0.text(a + (z - a) / 2, y, n, ha='center', va='center', fontsize=9, color='white',
                        fontweight='bold')
    a0.set_yticks([0, 1])
    a0.set_yticklabels(['relcal 260909', 'abscal 260519'], fontsize=11)
    a0.set_ylim(-0.6, 1.6)
    for x, lab in ((utc(2025, 4, 17), 'mirror alignment\n04-17'), (utc(2025, 8, 1), 'snowstorm\nrecovery ≈08-01'),
                   (utc(2025, 8, 28), 'mirror alignment\n≈08-28')):
        a0.axvline(x, color='black', linestyle=':', linewidth=1.5)
        a0.text(x, 1.62, lab, ha='center', va='bottom', fontsize=9)
    style_ax(a0, None, None, None, date=False, legend=None)
    a0.set_title('Calibration coverage (white = no record: every group in that window fails to load)',
                 fontsize=12, fontweight='bold', pad=34)
    bottom = np.zeros(len(weeks))
    for key, lab, col in cats:
        v = np.array([wk[w][key] for w in weeks], float)
        a1.bar(weeks, v, bottom=bottom, width=6, color=col, edgecolor='white', linewidth=0.8,
               label=lab, align='edge')
        bottom += v
    a1.axvline(TPOST, color='black', linestyle='--', linewidth=2, label='2025-09-01: start of Sep–Dec')
    pre = sum(wk[w]['archived'] for w in weeks if w < TPOST) / sum(sum(wk[w].values()) for w in weeks if w < TPOST)
    post = sum(wk[w]['archived'] for w in weeks if w >= TPOST) / sum(sum(wk[w].values()) for w in weeks if w >= TPOST)
    a1.text(utc(2025, 3, 20), bottom.max() * 0.55, f'before Sep: {100 * pre:.1f}% archived', fontsize=13,
            fontweight='bold', ha='center')
    a1.text(utc(2025, 10, 22), bottom.max() * 1.02, f'Sep–Dec: {100 * post:.1f}% archived', fontsize=13,
            fontweight='bold', ha='center')
    a1.set_xlim(T0, T1)
    style_ax(a1, None, 'Week Starting', 'Expected (obs, wafer, band) groups', legend='upper left')
    print(f'  5.1: archived before Sep {100 * pre:.1f}%, Sep–Dec {100 * post:.1f}%')
    save(fig, 'Metadata Coverage Sets the Usable Period', f'{out}/lat_s51_metadata_coverage_{VERSION}.png')


# ------------------------------------------------------------------ 5.2
def fig_52(out):
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    day = collections.defaultdict(lambda: [0.0, 0.0, 0, 0])
    for o, ts, a, s in con.execute(
            'select obs_id,total_samples,acu_drops,smurfgaps from obs where success=1 and total_samples>0'):
        t = ts2dt(int(o.split('_')[1]))
        if t < utc(2025, 11, 1):
            continue
        k = utc(t.year, t.month, t.day)
        poss = ts + (a or 0) + (s or 0)
        day[k][0] += a or 0
        day[k][1] += poss
        day[k][2] += 1
        day[k][3] += (a or 0) > 0
    days = sorted(day)
    frac = [100 * day[k][0] / day[k][1] for k in days]
    gfrac = [100 * day[k][3] / day[k][2] for k in days]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(days, frac, width=0.8, color='#ff7f0e', label='share of archived samples flagged by acu_drops')
    ax.plot(days, gfrac, 'o-', color='darkred', linewidth=2, markersize=6,
            label='share of archived groups with any acu_drops flag')
    ax.axvline(utc(2025, 11, 25, 20, 58), color='black', linestyle='--', linewidth=2,
               label='sotodlib PR 1457 (bookbinder writes ACU flags), 11-25 20:58')
    ax.set_ylim(0, 100)
    style_ax(ax, None, 'Observation day (UTC)', 'Percent', legend='upper left')
    save(fig, 'ACU-drop Flags Start When Books Gain ACU Flag Fields', f'{out}/lat_s52_acu_drops_onset_{VERSION}.png',
         'Books bound before the bookbinder change carry no ACU flags at all, so nothing is flagged before 11-25. '
         'The size of each flag comes from the buffer bug (gap ± 200 × n_dets samples), shown in the next figure.')


# ------------------------------------------------------------------ 5.3
def fig_53(out):
    ids, info = load_info()
    err = load_errlog(info)
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    rows = collections.defaultdict(dict)
    for o, w, b, ok, n0, nf, wn in con.execute(
            "select obs_id,wafer,band,success,det_0_starting_ndets,det_35_tod_stats_ndets,noise_T_white_noise_q50 "
            "from obs where obs_id like '%lati4%' and band in ('f090','f150')"):
        rows[(w, b)][o] = (ok, n0, nf, wn)
    t_lo, t_hi = utc(2025, 9, 1), utc(2025, 12, 13)
    colors = {'ws0': '#d62728', 'ws1': '#1f77b4', 'ws2': '#2ca02c'}
    names = {'ws0': 'ws0 (mv14)', 'ws1': 'ws1 (mv32)', 'ws2': 'ws2 (mv49)'}
    fig, axes = plt.subplots(3, 2, figsize=(20, 12), sharex=True)
    for col, b in enumerate(['f150', 'f090']):
        for ws in ['ws1', 'ws2', 'ws0']:
            o_ok = [(ts2dt(info[o][0]), v) for o, v in rows[(ws, b)].items()
                    if o in info and v[0] and t_lo <= ts2dt(info[o][0]) < t_hi]
            o_lost = [(ts2dt(info[o][0]), err.get((o, ws, b), ('?', '?'))[1]) for o, v in rows[(ws, b)].items()
                      if o in info and not v[0] and t_lo <= ts2dt(info[o][0]) < t_hi]
            c = colors[ws]
            axes[0, col].scatter([t for t, _ in o_ok], [v[1] for _, v in o_ok], s=14, alpha=0.6, color=c,
                                 label=names[ws])
            axes[1, col].scatter([t for t, _ in o_ok], [v[2] for _, v in o_ok], s=14, alpha=0.6, color=c,
                                 label=f'{names[ws]} archived')
            if ws == 'ws0':
                ln = [t for t, s in o_lost if s == 'noise']
                lo = [t for t, s in o_lost if s != 'noise']
                axes[1, col].scatter(ln, [-25] * len(ln), marker='x', s=40, color='black',
                                     label=f'ws0 group lost at noise ({len(ln)})')
                axes[1, col].scatter(lo, [-60] * len(lo), marker='|', s=60, color='grey',
                                     label=f'ws0 group lost at another step ({len(lo)})')
            pts =[(t, v[3] * 1e6) for t, v in o_ok if v[3]]
            axes[2, col].scatter([t for t, _ in pts], [y for _, y in pts], s=14, alpha=0.6, color=c,
                                 label=names[ws])
        lo_, hi_ = NOISE_LIM[b]
        axes[2, col].axhline(hi_, color='red', linestyle='--', linewidth=2, label=f'noise cut max {hi_}')
        axes[2, col].axhline(lo_, color='orange', linestyle='--', linewidth=2, label=f'noise cut min {lo_}')
        axes[2, col].set_yscale('log')
        for ax in axes[:, col]:
            for x, lab in MV14_RETUNES:
                ax.axvline(x, color='black', linestyle=':', linewidth=1.5)
        for x, lab in MV14_RETUNES:
            axes[0, col].text(x, 420, lab + ' retune ', fontsize=9, rotation=90,
                              ha='right', va='bottom')
        axes[0, col].set_ylim(0, 1000)
        axes[1, col].set_ylim(-90, 900)
        style_ax(axes[0, col], f'{b}: starting detectors per group', None, 'Starting detectors',
                 legend='lower left')
        style_ax(axes[1, col], f'{b}: detectors kept after preprocessing', None, 'Detectors kept',
                 legend='upper right', fs=8)
        style_ax(axes[2, col], f'{b}: median white noise of kept detectors', 'Observation Time',
                 'White noise (µK$_{CMB}$/√Hz)', legend='upper left', fs=8)
    save(fig, 'i4 ws0 (mv14): Intermittent Noise Before 10-22, Persistent After Its Retunes', f'{out}/lat_s53_mv14_retune_{VERSION}.png',
         'Each point is one (obs, wafer) group on tube i4, 2025-09-01 to 12-12. Dotted lines: retunes. mv14 already had '
         'noisy episodes before 10-22 (lost groups in mid-Sep and mid-Oct); after its 10-22 retune it stays noisy, so whole '
         'groups exceed the noise-cut maximum; after the 10-30 retune '
         'det_match drops its SMuRF bands 0–3 and the starting count halves. mv32 and mv49 are unaffected.')


# ------------------------------------------------------------------ 5.4
def load_pwv():
    ts, pv = [], []
    for f in sorted(glob.glob(PWV_GLOB)):
        n = int(os.path.basename(f).split('_')[-1].split('.')[0])
        if n < 1752000000 or n > 1766000000:
            continue
        with h5py.File(f, 'r') as h:
            d = h['apex_pwv'][:]
        ts.append(d['timestamp'])
        pv.append(d['pwv'])
    t = np.concatenate(ts)
    p = np.concatenate(pv)
    o = np.argsort(t)
    return t[o], p[o]


def fig_54(out):
    ids, info = load_info()
    pt, pp = load_pwv()
    good = np.isfinite(pp) & (pp > 0) & (pp < 20)
    pt, pp = pt[good], pp[good]
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    data = collections.defaultdict(list)
    for o, b, wn, nf in con.execute(
            'select obs_id,band,noise_T_white_noise_q50,det_35_tod_stats_ndets from obs '
            'where success=1 and total_samples>0'):
        if o not in info or not wn or wn <= 0 or (nf or 0) <= 10:
            continue
        st, sp, fl, wsl, el = info[o]
        if ts2dt(st) < TPOST:
            continue
        i0, i1 = np.searchsorted(pt, [st, sp])
        if i1 <= i0:
            continue
        pw = np.median(pp[i0:i1]) / np.sin(np.radians(el))
        ph = next((n for n, a, z, c in PHASES if a <= ts2dt(st) < z), None)
        data[b].append((pw, wn / np.sqrt(2) * 1e6, ph))
    bins = np.array([0.3, 0.5, 0.7, 0.9, 1.1, 1.4, 1.8, 2.4, 3.2])
    fig, axes = plt.subplots(1, 4, figsize=(40, 6.5))
    print('  5.4: Phase 3 / Phase 2 NET ratio, raw vs at matched PWV/sin(el)')
    for ax, b in zip(axes, ['f090', 'f150', 'f220', 'f280']):
        arr = data[b]
        allv = np.array([v for _, v, _ in arr])
        meds = {}
        for name, a, z, c in PHASES:
            x = np.array([p for p, v, ph in arr if ph == name])
            y = np.array([v for p, v, ph in arr if ph == name])
            if not len(x):
                continue
            ax.scatter(x, y, s=10, alpha=0.15, color=c)
            bx, by = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (x >= lo) & (x < hi)
                if m.sum() >= 30:
                    bx.append(np.median(x[m]))
                    by.append(np.median(y[m]))
            meds[name] = (np.array(bx), np.array(by), np.median(x), np.median(y))
            ax.plot(bx, by, 'o-', color=c, linewidth=2.5, markersize=8,
                    label=f'{name}: median PWV/sin(el) {np.median(x):.2f} mm, median NET {np.median(y):.0f}')
        if 'Phase 2' in meds and 'Phase 3' in meds:
            x2, y2, px2, py2 = meds['Phase 2']
            x3, y3, px3, py3 = meds['Phase 3']
            pred = np.interp(px3, x2, y2)
            ax.annotate('', xy=(px3, py3), xytext=(px3, pred),
                        arrowprops=dict(arrowstyle='->', color='black', lw=2))
            raw = py3 / py2
            matched = py3 / pred
            pwv_part = pred / py2
            ax.text(0.02, 0.04, f'Phase 3 / Phase 2 median NET: {raw:.3f}\n'
                                f'  from higher PWV (Phase 2 curve): {pwv_part:.3f}\n'
                                f'  at matched PWV: {matched:.3f}',
                    transform=ax.transAxes, fontsize=10, family='monospace',
                    bbox=dict(facecolor='white', alpha=0.85, edgecolor='grey'))
            print(f'    {b}: raw {raw:.3f}  pwv-explained {pwv_part:.3f}  matched {matched:.3f}  '
                  f'(PWV/sin el: P2 {px2:.2f}, P3 {px3:.2f})')
        ax.set_xscale('log')
        ax.set_xlim(0.25, 4)
        lo, hi = np.quantile(allv, [0.01, 0.97])
        ax.set_ylim(lo * 0.9, hi * 1.05)
        ax.set_title(b, fontsize=14, fontweight='bold')
        style_ax(ax, None, 'APEX PWV / sin(el) during the observation (mm)', 'Per-detector NET (µK·√s)',
                 date=False, legend='upper left', fs=9)
    save(fig, 'Phase 3 NET Rise vs PWV', f'{out}/lat_s54_net_vs_pwv_{VERSION}.png',
         'Each point is one archived (obs, wafer) group from 2025-09-01 on: group-median NET against the median APEX PWV '
         'over the observation divided by sin(elevation). Lines: medians in PWV bins with ≥ 30 groups. The arrow goes '
         'from the Phase 2 curve at Phase 3\'s median PWV to Phase 3\'s median NET: the part PWV does not explain.')


# ------------------------------------------------------------------ 5.5
def fig_55(out):
    d = np.load(DETS, allow_pickle=True)
    m = d['band'] == 'f090'
    tube, wafer, sid = d['tube'][m], d['wafer'][m], d['stream_id'][m]
    wnK = d['wn_K'][m].astype(float) * 1e6
    ab, rf = d['abscal_cmb'][m], d['rel_factor'][m]
    ok = np.isfinite(wnK) & (wnK > 0) & np.isfinite(ab) & np.isfinite(rf) & (ab > 0)
    wnP = np.where(ok, wnK / (ab * rf), np.nan)    # uK / (K/pW) = 1e-6 pW = aW/rtHz
    keys = sorted({(t, w, s) for t, w, s in zip(tube[ok], wafer[ok], sid[ok])},
                  key=lambda k: np.median(ab[ok & (tube == k[0]) & (wafer == k[1])]))
    vk, vp, labs, abm, fmin = [], [], [], [], []
    for t, w, s in keys:
        sel = ok & (tube == t) & (wafer == w)
        vk.append(wnK[sel])
        vp.append(wnP[sel])
        a = np.median(ab[sel])
        abm.append(a)
        fmin.append(100 * np.mean(wnK[sel] < 250))
        labs.append(f'{t.replace("lat", "")} {w}\n{s.replace("ufm_", "")}\nabscal {a:.1f}')
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(18, 11), sharex=True)
    hl = ['mv34', 'mv14']
    cols = ['#d62728' if any(h in l for h in hl) else '#1f77b4' for l in labs]
    for ax, vals, yl in ((a0, vk, 'White noise (µK$_{CMB}$/√Hz)'), (a1, vp, 'White noise in pW (aW/√Hz)')):
        bp = ax.boxplot(vals, showfliers=False, patch_artist=True, widths=0.6)
        for patch, c in zip(bp['boxes'], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        for med in bp['medians']:
            med.set_color('black')
            med.set_linewidth(2)
        ax.set_ylabel(yl, fontsize=12)
        ax.grid(True, alpha=0.3, linestyle=':')
        ax.set_axisbelow(True)
    a0.axhspan(250, 900, color='green', alpha=0.06)
    a0.axhline(250, color='orange', linestyle='--', linewidth=2, label='noise cut min 250 (current)')
    a0.axhline(175, color='green', linestyle='--', linewidth=2, label='proposed min 175')
    a0.axhline(900, color='red', linestyle='--', linewidth=2, label='noise cut max 900')
    for i, f in enumerate(fmin):
        a0.text(i + 1, 105, f'{f:.0f}%\n< 250', ha='center', va='bottom', fontsize=9,
                color='#d62728' if f > 10 else 'black')
    a0.set_ylim(100, 1000)
    a0.set_yscale('log')
    a0.legend(loc='upper left', fontsize=10)
    a0.set_title('In K$_{CMB}$: low-abscal wafers sit below the 250 minimum', fontsize=13, fontweight='bold')
    a1.set_title('In pW (before abscal): every wafer has ordinary noise', fontsize=13, fontweight='bold')
    a1.set_xticks(range(1, len(labs) + 1))
    a1.set_xticklabels(labs, fontsize=9)
    a1.set_xlabel('f090 wafer (ordered by median abscal_cmb, K/pW)', fontsize=12)
    save(fig, 'f090 Noise Floor: a Calibration Effect, Not Quiet Detectors',
         f'{out}/lat_s55_f090_wafer_noise_{VERSION}.png',
         'Boxes: 25–75% of f090 detectors entering the noise step (32 Sep–Dec observations, 57,764 detectors), whiskers '
         '1.5 IQR. Red: the two lowest-abscal wafers. White noise in pW = white noise in K_CMB ÷ (abscal_cmb × rel_factor).')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--only', default='51,52,53,54,55')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for k in a.only.split(','):
        {'51': fig_51, '52': fig_52, '53': fig_53, '54': fig_54, '55': fig_55}[k.strip()](a.out)


if __name__ == '__main__':
    main()
