#!/usr/bin/env python3
"""Compare the most recent SAT data with the history of the ISO-SAT v4 (260702) archives.

Every metric is a weighted mean over (obs, wafer, band) groups, so it can be evaluated for
any time window. The recent window (the last --recent-days) is compared with every earlier
window of the same length (stepped by 7 days) in the platform's baseline period, which starts
where the current calibration products start (det_cal 260217m from 2026-01-08 for satp1 and
satp3; all of satp2), so a change of calibration does not look like an anomaly.

Two scores per metric:
  raw z      = (recent - median of historical windows) / robust sd of those windows
  PWV-adj z  = the same for (window value - value expected from the window's APEX PWV mix),
               where the expectation is the baseline's mean per PWV bin. October-November is
               the wet season, so this separates weather from changes in the instrument or
               the pipeline. Operational metrics (hours, processing, metadata, crashes,
               starting detectors) are scored raw only.

Groups are the obsdb's expected groups: rows the stats DB keeps for wafers that were not in
the observation's wafer_slots_list are dropped. Loss reasons come from the preprocessing
logs via preprocessing_attrition_<platform>_260702.csv. Detector cuts are summed by step
NAME (satp2's det_<N> numbering is offset by one), as a fraction of 860 per wafer. Sample
flags are flagged / (total_samples + flagged), as on the wiki page.

Usage:
  python3 sat_recent_vs_history.py --recent-days 30                 # monthly child page
  python3 sat_recent_vs_history.py --recent-days 7 --end 2026-11-16  # weekly update
"""

import argparse
import datetime as dt
import glob
import html
import json
import os
import re
import sqlite3

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CUTS = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/cuts_stats'
META = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata'
PWV_GLOB = f'{META}/ancil/pwv-apex/apex_pwv_*.h5'
NDET_WAFER = 860.0
DAY = 86400.0
UTC = dt.timezone.utc

PLATFORMS = {
    # load_start: first data loaded (satp1: after the 2024-25 retrofit), used for the time
    # series and last year's value. base_start: start of the comparison baseline.
    'satp1': dict(bands=['f090', 'f150'], load_start='2025-03-01', base_start='2026-01-08', color='#1f77b4'),
    'satp2': dict(bands=['f220', 'f280'], load_start=None, base_start=None, color='#9467bd'),
    'satp3': dict(bands=['f090', 'f150'], load_start=None, base_start='2026-01-08', color='#ff7f0e'),
}
EVENTS = {
    'satp1': [('2026-01-08', 'det_cal 260217m'), ('2026-06-11', 'bias command')],
    'satp2': [],
    'satp3': [('2026-01-08', 'det_cal 260217m')],
}
CUT_STEPS = ['noise', 'noisy_subscan_flags', 'ptp_flags', 'cut_bad_dist', 'detcal_nan_cuts',
             'dark_dets', 'fp_flags', 'det_bias_flags', 'trends', 'glitches']
FLAGS = {'turnaround': ['turnaround_flags'], 'noisy_subscan': ['noisy_subscan_flags'],
         'smurfgaps': ['smurfgaps'], 'glitches': ['glitches_pre_hwpss', 'glitches_post_hwpss'],
         'jumps': ['jumps_slow', 'jumps_2pi'], 'source': ['source_flags']}
LOSS = ['noise', 'noisy_subscan_flags', 'cut_bad_dist', 'ptp_flags', 'no_metadata', 'crash',
        'other_step', 'not_attempted']
LOSS_STEP = {'noise', 'noisy_subscan_flags', 'cut_bad_dist', 'ptp_flags'}

# name, label, direction (+1 higher is worse, -1 lower is worse, 0 context), PWV-adjusted
METRICS = [
    ('obs_hours', 'Observing hours / week', -1, False),
    ('processed_frac', 'Obsdb CMB obs processed', -1, False),
    ('archive_frac', 'Groups reaching proc archive', -1, True),
    ('lost_noise', 'Groups lost: noise', +1, True),
    ('lost_noisy_subscan_flags', 'Groups lost: noisy_subscan', +1, True),
    ('lost_cut_bad_dist', 'Groups lost: cut_bad_dist', +1, True),
    ('lost_ptp_flags', 'Groups lost: ptp_flags', +1, True),
    ('lost_other_step', 'Groups lost: other steps', +1, True),
    ('lost_no_metadata', 'Groups lost: no metadata', +1, False),
    ('lost_crash', 'Groups lost: crash', +1, False),
    ('lost_not_attempted', 'Groups lost: not attempted', +1, False),
    ('start_frac', 'Starting dets / 860', -1, False),
    ('yield', 'Final dets / 860', -1, True),
    ('cut_noise', 'Det cut: noise', +1, True),
    ('cut_noisy_subscan_flags', 'Det cut: noisy_subscan', +1, True),
    ('cut_ptp_flags', 'Det cut: ptp_flags', +1, True),
    ('cut_cut_bad_dist', 'Det cut: cut_bad_dist', +1, True),
    ('cut_detcal_nan_cuts', 'Det cut: detcal_nan', +1, True),
    ('cut_det_bias_flags', 'Det cut: det_bias_flags', +1, True),
    ('cut_dark_dets', 'Det cut: dark_dets', +1, True),
    ('cut_fp_flags', 'Det cut: fp_flags', +1, True),
    ('flag_total', 'Samples flagged: total', +1, True),
    ('flag_noisy_subscan', 'Samples flagged: noisy_subscan', +1, True),
    ('flag_turnaround', 'Samples flagged: turnaround', +1, False),
    ('flag_smurfgaps', 'Samples flagged: smurfgaps', +1, False),
    ('flag_glitches', 'Samples flagged: glitches', +1, True),
    ('wn_T', 'White noise T', +1, True),
    ('wn_Q', 'White noise Q (demod)', +1, True),
    ('fknee_Q', 'f_knee Q', +1, True),
    ('pwv', 'APEX PWV (median)', 0, False),
]
LABEL = {m: l for m, l, _, _ in METRICS}
DIRECTION = {m: d for m, _, d, _ in METRICS}
ADJUST = {m: a for m, _, _, a in METRICS}
LABEL['present_frac'] = 'Wafer in observations'
DIRECTION['present_frac'] = -1
ADJUST['present_frac'] = False
DRY_PWV = 2.0
DRY_METRICS = ['archive_frac', 'lost_noise', 'lost_cut_bad_dist', 'cut_detcal_nan_cuts', 'cut_det_bias_flags',
               'flag_noisy_subscan', 'wn_Q', 'fknee_Q']
LOG_METRICS = {'wn_T', 'wn_Q', 'fknee_Q'}
OBS_METRICS = {'obs_hours', 'processed_frac', 'pwv'}
KEY_SERIES = ['archive_frac', 'yield', 'flag_total', 'wn_Q', 'pwv']
WAFER_METRICS = ['archive_frac', 'yield', 'lost_noise', 'cut_detcal_nan_cuts', 'flag_total', 'wn_Q']
PWV_BINS = np.array([0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 99])
Z_ANOM, Z_WATCH = 3.0, 2.0
MIN_GROUPS_ANOM = 300     # fewer recent groups than this: report as 'watch' at most


def ts(s):
    return dt.datetime.strptime(s, '%Y-%m-%d').replace(tzinfo=UTC).timestamp()


def iso(t):
    return dt.datetime.fromtimestamp(t, UTC).strftime('%Y-%m-%d')


def floor_of(m):
    if m in LOG_METRICS:
        return 0.02           # 2% in log space
    if m == 'obs_hours':
        return 2.0
    if m == 'pwv':
        return 0.05
    return 0.002              # 0.2 percentage points


# ------------------------------------------------------------------ loading

def load_pwv(t0, t1):
    """APEX PWV from the tracked archive (plus the local fill-only cache); never queries ESO."""
    import apex_pwv_archive
    return apex_pwv_archive.load(t0, t1)


def obs_pwv(starts, durs, pt, pp):
    i0 = np.searchsorted(pt, starts)
    i1 = np.searchsorted(pt, starts + np.nan_to_num(durs, nan=3600.0))
    out = np.full(len(starts), np.nan)
    for k, (a, b) in enumerate(zip(i0, i1)):
        if b > a:
            out[k] = np.median(pp[a:b])
        elif 0 < a < len(pt) and pt[a] - starts[k] < 1800:
            out[k] = pp[a]
    return out


def load_obsdb(p, t0, end):
    con = sqlite3.connect(f'file:{META}/{p}/{p}_obsdb_240911m_local.sqlite?mode=ro', uri=True)
    df = pd.read_sql_query("select obs_id, duration, wafer_slots_list from obs "
                           "where type='obs' and subtype='cmb'", con)
    df['t'] = df['obs_id'].str.split('_').str[1].astype(float)
    df = df[(df['t'] >= t0) & (df['t'] < end)].copy()
    pt, pp = load_pwv(t0, end)
    df['pwv'] = obs_pwv(df['t'].to_numpy(), df['duration'].to_numpy(dtype=float), pt, pp)
    return df.sort_values('t').reset_index(drop=True)


def load_stats(db, t0, end):
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    cols = [r[1] for r in con.execute('pragma table_info(obs)')]
    det_cols = sorted((c for c in cols if re.match(r'det_\d+_.*_ndets$', c)), key=lambda c: int(c.split('_')[1]))
    want = (['obs_id', 'wafer', 'band', 'success', 'failure_step', 'total_samples'] + det_cols
            + sorted({c for v in FLAGS.values() for c in v})
            + ['noise_T_white_noise_q50', 'noise_Q_white_noise_q50', 'noise_Q_fknee_q50'])
    df = pd.read_sql_query('select ' + ','.join(f'"{c}"' for c in want) + ' from obs', con)
    df['t'] = df['obs_id'].str.split('_').str[1].astype(float)
    df = df[(df['t'] >= t0) & (df['t'] < end)].reset_index(drop=True)
    nd = df[det_cols].to_numpy(dtype=float)
    names = [re.match(r'det_\d+_(.*)_ndets$', c).group(1) for c in det_cols]
    prev, cur = nd[:, :-1], nd[:, 1:]
    cut = np.where(np.isfinite(prev) & np.isfinite(cur), prev - cur, 0.0)
    for s in CUT_STEPS:
        idx = [k for k, n in enumerate(names[1:]) if n == s]
        df[f'c_{s}'] = cut[:, idx].sum(axis=1) if idx else 0.0
    df['start'] = nd[:, 0]
    df['final'] = nd[:, -1]
    return df.drop(columns=det_cols)


def load_attrition(p):
    f = f'{CUTS}/{p}_260702/analysis/preprocessing_attrition_{p}_260702.csv'
    if not os.path.exists(f):
        return pd.DataFrame(columns=['obs_id', 'wafer', 'band', 'loss'])
    a = pd.read_csv(f, dtype=str, keep_default_na=False)

    def cls(reason, kind):
        if 'LoaderError' in reason or 'no metadata' in reason.lower():
            return 'no_metadata'
        if kind == 'Pipeline Run Error':
            return 'crash'
        if reason in LOSS_STEP:
            return reason
        if reason.startswith('(') or not reason:
            return 'not_attempted'
        return 'other_step'
    a['loss'] = [cls(r, k) for r, k in zip(a['reason'], a['error_kind'])]
    return a[['obs_id', 'wafer', 'band', 'loss']].drop_duplicates(['obs_id', 'wafer', 'band'], keep='last')


def build(p, end, db_tmpl):
    cfg = PLATFORMS[p]
    t0 = ts(cfg['load_start']) if cfg['load_start'] else 0.0
    st = load_stats(db_tmpl.format(p=p), t0, end)
    st = st[st['band'].isin(cfg['bands'])]
    od = load_obsdb(p, max(t0, st['t'].min()), end)
    # expected groups only: drop rows for wafers that were not in the observation
    slots = dict(zip(od['obs_id'], od['wafer_slots_list'].fillna('')))
    keep = np.array([w in slots.get(o, '') for o, w in zip(st['obs_id'], st['wafer'])])
    n_drop = int((~keep).sum())
    st = st[keep].copy()
    st = st.merge(load_attrition(p), on=['obs_id', 'wafer', 'band'], how='left')
    archived = np.isfinite(st['final']) & (st['final'] > 0)
    st['archived'] = archived.astype(float)
    st.loc[archived, 'loss'] = ''
    unk = (~archived) & st['loss'].isna()
    st.loc[unk & (st['failure_step'] == 'processing'), 'loss'] = 'crash'
    st.loc[unk & (st['failure_step'] != 'processing'), 'loss'] = 'not_attempted'
    st['loss'] = st['loss'].fillna('other_step')
    st = st.merge(od[['obs_id', 'pwv']], on='obs_id', how='left')
    od['processed'] = od['obs_id'].isin(set(st['obs_id'])).astype(float)
    # obs newer than the newest processed one were not in the last update's obs list: not a loss
    od.loc[od['t'] > st['t'].max(), 'processed'] = np.nan
    return st.sort_values('t').reset_index(drop=True), od, n_drop


# ------------------------------------------------------------------ per-group arrays

def group_arrays(st):
    """metric -> (v, w): the window value of a metric is sum(w v) / sum(w) (log metrics: exp of it)."""
    A = {}
    n = len(st)
    one = np.ones(n)
    arch = st['archived'].to_numpy()
    A['archive_frac'] = (arch, one)
    for k in LOSS:
        A[f'lost_{k}'] = ((st['loss'] == k).to_numpy(dtype=float), one)
    start = st['start'].to_numpy(dtype=float)
    has = np.isfinite(start) & (start > 0)
    hw = has.astype(float)
    A['start_frac'] = (np.where(has, start, 0) / NDET_WAFER, hw)
    A['yield'] = (np.where(has, np.nan_to_num(st['final'].to_numpy(dtype=float)), 0) / NDET_WAFER, hw)
    for s in CUT_STEPS:
        A[f'cut_{s}'] = (np.where(has, st[f'c_{s}'].to_numpy(dtype=float), 0) / NDET_WAFER, hw)
    tot = np.nan_to_num(st['total_samples'].to_numpy(dtype=float))
    fl = {k: np.nan_to_num(st[cols].to_numpy(dtype=float)).sum(axis=1) for k, cols in FLAGS.items()}
    allf = sum(fl.values())
    poss = tot + allf                     # wiki-page definition: possible = total_samples + flagged
    fw = np.where((arch > 0) & (tot > 0), poss, 0.0)
    den = np.where(poss > 0, poss, 1.0)
    for k, f in fl.items():
        A[f'flag_{k}'] = (np.where(fw > 0, f / den, 0), fw)
    A['flag_total'] = (np.where(fw > 0, allf / den, 0), fw)
    for m, c in [('wn_T', 'noise_T_white_noise_q50'), ('wn_Q', 'noise_Q_white_noise_q50'),
                 ('fknee_Q', 'noise_Q_fknee_q50')]:
        x = st[c].to_numpy(dtype=float)
        ok = (arch > 0) & np.isfinite(x) & (x > 0)
        A[m] = (np.where(ok, np.log(np.where(ok, x, 1.0)), 0), ok.astype(float))
    return A


def pwv_expectation(v, w, pwv, base):
    """Per-group expected value from the baseline's weighted mean in the group's PWV bin."""
    b = np.digitize(np.nan_to_num(pwv, nan=-1), PWV_BINS) - 1
    good = np.isfinite(pwv)
    W0 = (w * base).sum()
    glob = (w * v * base).sum() / W0 if W0 > 0 else np.nan
    mu = np.full(len(v), glob)
    for k in range(len(PWV_BINS) - 1):
        sel = base & good & (b == k)
        Wk = w[sel].sum()
        if Wk > 0 and sel.sum() >= 20:
            mu[good & (b == k)] = (w[sel] * v[sel]).sum() / Wk
    return mu


class Windows:
    """Fast weighted window sums via cumulative sums over time-sorted groups."""

    def __init__(self, t, v, w, mu=None):
        self.t = t
        self.cw = np.concatenate([[0], np.cumsum(w)])
        self.cv = np.concatenate([[0], np.cumsum(w * v)])
        self.cn = np.concatenate([[0], np.cumsum(w > 0)])
        self.cm = np.concatenate([[0], np.cumsum(w * mu)]) if mu is not None else None

    def __call__(self, a, b):
        i0, i1 = np.searchsorted(self.t, [a, b])
        W = self.cw[i1] - self.cw[i0]
        n = self.cn[i1] - self.cn[i0]
        if W <= 0:
            return np.nan, np.nan, 0.0, 0
        val = (self.cv[i1] - self.cv[i0]) / W
        exp = (self.cm[i1] - self.cm[i0]) / W if self.cm is not None else np.nan
        return val, exp, W, n


def out_value(m, x):
    return float(np.exp(x)) if (m in LOG_METRICS and np.isfinite(x)) else float(x)


def robust(vals, x, m):
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    if len(vals) < 5 or not np.isfinite(x):
        return dict(z=np.nan, med=np.nan, p05=np.nan, p95=np.nan, n=len(vals), worse_than=np.nan)
    med = float(np.median(vals))
    sd = max(1.4826 * float(np.median(np.abs(vals - med))), floor_of(m))
    d = DIRECTION.get(m, 0) or 1
    return dict(z=float((x - med) / sd), med=med, p05=float(np.quantile(vals, 0.05)),
                p95=float(np.quantile(vals, 0.95)), n=len(vals),
                worse_than=float(np.mean(d * vals < d * x)))


def score(t, v, w, mu, starts, L, r0, end, m, last_year=None):
    """Raw and PWV-adjusted scores of the recent window against historical windows."""
    win = Windows(t, v, w, mu)
    rv, rexp, rW, rn = win(r0, end)
    hv, hres = [], []
    for s in starts:
        val, exp, W, n = win(s, s + L)
        if n >= 20 and W >= 0.3 * rW:
            hv.append(val); hres.append(val - exp)
    raw = robust(hv, rv, m)
    out = dict(recent=out_value(m, rv), n_recent=int(rn), hist_med=out_value(m, raw['med']) if np.isfinite(raw['med']) else np.nan,
               hist_p05=out_value(m, raw['p05']) if np.isfinite(raw['p05']) else np.nan,
               hist_p95=out_value(m, raw['p95']) if np.isfinite(raw['p95']) else np.nan,
               z_raw=raw['z'], worse_than=raw['worse_than'], n_windows=raw['n'])
    if mu is not None and ADJUST.get(m):
        adj = robust(hres, rv - rexp, m)
        out.update(expected_at_pwv=out_value(m, rexp), z_adj=adj['z'])
    if last_year is not None:
        out['last_year'] = out_value(m, win(*last_year)[0])
    return out


def obs_window_values(od, a, b, L):
    g = od[(od['t'] >= a) & (od['t'] < b)]
    if not len(g):
        return {}
    return dict(obs_hours=np.nansum(g['duration'].to_numpy(dtype=float)) / 3600.0 / (L / (7 * DAY)),
                processed_frac=g['processed'].mean() if g['processed'].notna().any() else np.nan,
                pwv=float(np.nanmedian(g['pwv'])) if g['pwv'].notna().any() else np.nan)


def analyse(p, st, od, r0, end, L):
    cfg = PLATFORMS[p]
    base_start = ts(cfg['base_start']) if cfg['base_start'] else st['t'].min()
    starts = np.arange(base_start, r0 - L + 1, 7 * DAY)
    ly = (r0 - 365 * DAY, end - 365 * DAY)
    res, weekly, wafers = {}, {}, []
    od_starts = starts
    for b in cfg['bands']:
        g = st[st['band'] == b].reset_index(drop=True)
        t = g['t'].to_numpy()
        base = (t >= base_start) & (t < r0)
        A = group_arrays(g)
        pw = g['pwv'].to_numpy(dtype=float)
        e = {}
        for m, (v, w) in A.items():
            if m not in LABEL:
                continue
            mu = pwv_expectation(v, w, pw, base) if ADJUST[m] else None
            e[m] = score(t, v, w, mu, starts, L, r0, end, m, ly if ly[0] >= t.min() else None)
        # obsdb metrics (shared by the platform's bands)
        rec = obs_window_values(od, r0, end, L)
        hist = [obs_window_values(od, s, s + L, L) for s in od_starts]
        lyv = obs_window_values(od, *ly, L) if ly[0] >= od['t'].min() else {}
        for m in OBS_METRICS:
            r = robust([h.get(m, np.nan) for h in hist], rec.get(m, np.nan), m)
            e[m] = dict(recent=rec.get(m, np.nan), hist_med=r['med'], hist_p05=r['p05'], hist_p95=r['p95'],
                        z_raw=r['z'], worse_than=r['worse_than'], n_windows=r['n'], last_year=lyv.get(m, np.nan))
        e['_n_recent_groups'] = int(((t >= r0) & (t < end)).sum())
        # same comparison restricted to dry conditions, as a check on the PWV matching
        dry = {}
        for lab, sel in [('baseline', base & (pw < DRY_PWV)), ('recent', (t >= r0) & (t < end) & (pw < DRY_PWV))]:
            d = {'n': int(sel.sum())}
            for m in DRY_METRICS:
                v, w = A[m]
                W = w[sel].sum()
                d[m] = out_value(m, (w[sel] * v[sel]).sum() / W) if W > 0 else np.nan
            dry[lab] = d
        e['_dry'] = dry
        res[b] = e
        # weekly series for plots
        wk0 = (pd.Timestamp(t.min(), unit='s', tz='UTC').normalize() - pd.Timedelta(days=pd.Timestamp(t.min(), unit='s').weekday()))
        weeks = pd.date_range(wk0, pd.Timestamp(end, unit='s', tz='UTC'), freq='7D')
        rows = []
        for wks in weeks:
            a = wks.timestamp(); z = a + 7 * DAY
            row = {'week': wks}
            for m in KEY_SERIES:
                if m in OBS_METRICS:
                    row[m] = obs_window_values(od, a, z, 7 * DAY).get(m, np.nan)
                else:
                    v, w = A[m]
                    val, _, W, n = Windows(t, v, w)(a, z)
                    row[m] = out_value(m, val) if n >= 30 else np.nan
            rows.append(row)
        weekly[b] = pd.DataFrame(rows).set_index('week')
        # per wafer, scored against the wafer's own windows (PWV expectation from the band)
        for wf, gi in g.groupby('wafer').groups.items():
            gi = np.asarray(sorted(gi))
            tw = t[gi]
            if ((tw >= r0) & (tw < end)).sum() < 20 or (base[gi]).sum() < 200:
                continue
            for m in WAFER_METRICS:
                v, w = A[m]
                mu = pwv_expectation(v[gi], w[gi], pw[gi], base[gi]) if ADJUST[m] else None
                s = score(tw, v[gi], w[gi], mu, starts, L, r0, end, m)
                s.update(platform=p, band=b, wafer=wf, metric=m)
                wafers.append(s)
    # wafer presence: share of obsdb CMB obs whose wafer_slots_list includes the wafer
    ot = od['t'].to_numpy()
    for k in range(7):
        wf = f'ws{k}'
        pres = od['wafer_slots_list'].fillna('').str.contains(wf).to_numpy(dtype=float)
        if pres[ot < r0].sum() < 50:
            continue
        s = score(ot, pres, np.ones(len(pres)), None, starts, L, r0, end, 'present_frac')
        s.update(platform=p, band='all', wafer=wf, metric='present_frac')
        wafers.append(s)
    return res, weekly, wafers


# ------------------------------------------------------------------ formatting

def fmt_val(m, v):
    if v is None or not np.isfinite(v):
        return '–'
    if m in LOG_METRICS:
        return f'{v * 1e6:.1f}' if m.startswith('wn') else f'{v * 1e3:.0f} mHz'
    if m == 'obs_hours':
        return f'{v:.0f} h'
    if m == 'pwv':
        return f'{v:.2f} mm'
    return f'{100 * v:.1f}%' if abs(v) >= 0.001 or v == 0 else f'{100 * v:.2f}%'


def zkey(e):
    """The score used for flagging: PWV-adjusted where available, raw otherwise."""
    za = e.get('z_adj', np.nan)
    return za if np.isfinite(za) else e.get('z_raw', np.nan)


def classify(results):
    beyond, weather, watch = [], [], []
    for p, r in results.items():
        for b, e in r.items():
            for m, label, d, adj in METRICS:
                x = e.get(m, {})
                if not d or not x:
                    continue
                zr = d * x.get('z_raw', np.nan)
                za = d * x.get('z_adj', np.nan) if adj else np.nan
                item = dict(platform=p, band=b, metric=m, label=label, **x)
                if x.get('n_recent', MIN_GROUPS_ANOM) < MIN_GROUPS_ANOM:
                    if max(np.nan_to_num(zr), np.nan_to_num(za)) >= Z_WATCH:
                        item['label'] = label + ' (few groups)'
                        watch.append(item)
                    continue
                if adj and np.isfinite(za):
                    if za >= Z_ANOM:
                        beyond.append(item)
                    elif np.isfinite(zr) and zr >= Z_ANOM and za < Z_WATCH:
                        weather.append(item)
                    elif za >= Z_WATCH:
                        watch.append(item)
                elif np.isfinite(zr):
                    if zr >= Z_ANOM:
                        beyond.append(item)
                    elif zr >= Z_WATCH:
                        watch.append(item)
    k = lambda x: -abs(zkey(x))
    return sorted(beyond, key=k), sorted(weather, key=k), sorted(watch, key=k)


# ------------------------------------------------------------------ figures

def fig_heatmap(results, out, title):
    cols = [(p, b) for p in results for b in results[p]]
    ms = [m for m, *_ in METRICS]
    fig, axes = plt.subplots(1, 2, figsize=(2.3 * len(cols) * 2 + 5, 0.5 * len(ms) + 2.2), sharey=True)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#eeeeee')
    for ax, key, sub in [(axes[0], 'z_raw', 'Raw: recent window vs past windows'),
                         (axes[1], 'z_adj', 'After matching APEX PWV')]:
        z = np.full((len(ms), len(cols)), np.nan)
        for j, (p, b) in enumerate(cols):
            for i, m in enumerate(ms):
                e = results[p][b].get(m, {})
                zz = e.get(key, np.nan) if key == 'z_raw' else zkey(e)
                if DIRECTION[m] and np.isfinite(zz):
                    z[i, j] = DIRECTION[m] * zz
                txt = fmt_val(m, e.get('recent', np.nan))
                if key == 'z_raw':
                    txt += f"\n({fmt_val(m, e.get('hist_med', np.nan))})"
                elif np.isfinite(e.get('expected_at_pwv', np.nan)):
                    txt += f"\n(exp {fmt_val(m, e['expected_at_pwv'])})"
                ax.text(j, i, txt, ha='center', va='center', fontsize=7.5,
                        fontweight='bold' if np.isfinite(z[i, j]) and z[i, j] >= Z_ANOM else 'normal')
        im = ax.imshow(np.clip(z, -6, 6), cmap=cmap, vmin=-6, vmax=6, aspect='auto')
        ax.set_xticks(range(len(cols)), [f'{p}\n{b}' for p, b in cols], fontsize=10)
        ax.xaxis.tick_top()
        ax.set_title(sub, fontsize=12, pad=34)
    axes[0].set_yticks(range(len(ms)), [LABEL[m] for m in ms], fontsize=9.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label('z, signed so red = worse than usual', fontsize=10)
    fig.suptitle(title, fontsize=13)
    fig.savefig(out, dpi=105, bbox_inches='tight')
    plt.close(fig)


def fig_series(results, weekly, r0, end, out, months=14):
    cols = [(p, b) for p in results for b in results[p]]
    fig, axes = plt.subplots(len(KEY_SERIES), len(cols), figsize=(4.6 * len(cols), 2.5 * len(KEY_SERIES)),
                             sharex=True, squeeze=False)
    t_min = pd.Timestamp(r0, unit='s', tz='UTC') - pd.Timedelta(days=30 * months)
    R0, E = pd.Timestamp(r0, unit='s', tz='UTC'), pd.Timestamp(end, unit='s', tz='UTC')
    units = {'archive_frac': '%', 'yield': '%', 'flag_total': '%', 'wn_Q': '×10⁻⁶', 'pwv': 'mm'}
    for j, (p, b) in enumerate(cols):
        wk = weekly[p][b]
        wk = wk[wk.index >= t_min]
        c = PLATFORMS[p]['color']
        bs = PLATFORMS[p]['base_start']
        for i, m in enumerate(KEY_SERIES):
            ax = axes[i, j]
            sc = 1e6 if m == 'wn_Q' else (1.0 if m == 'pwv' else 100.0)
            e = results[p][b].get(m, {})
            ax.plot(wk.index, wk[m] * sc, 'o-', color=c, ms=3, lw=1.2)
            if np.isfinite(e.get('hist_med', np.nan)):
                ax.axhline(e['hist_med'] * sc, color='grey', ls='--', lw=1)
                ax.hlines(e['recent'] * sc, R0, E, color='black', lw=2.5)
            if np.isfinite(e.get('expected_at_pwv', np.nan)):
                ax.hlines(e['expected_at_pwv'] * sc, R0, E, color='green', lw=2, ls=':')
            ax.axvspan(R0, E, color='gold', alpha=0.2, lw=0)
            if bs:
                ax.axvspan(t_min, pd.Timestamp(bs, tz='UTC'), color='grey', alpha=0.08, lw=0)
            for d, lab in EVENTS[p]:
                td = pd.Timestamp(d, tz='UTC')
                if td >= t_min:
                    ax.axvline(td, color='k', ls=':', lw=1)
                    if i == 0:
                        ax.text(td, 0.98, ' ' + lab, transform=ax.get_xaxis_transform(), fontsize=7, va='top', rotation=90)
            if j == 0:
                ax.set_ylabel(f'{LABEL[m]}\n[{units[m]}]', fontsize=9)
            if i == 0:
                ax.set_title(f'{p} {b}', fontsize=12)
            ax.grid(alpha=0.3, ls=':')
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            ax.tick_params(axis='x', rotation=45, labelsize=8)
    fig.suptitle('Weekly values. Dashed: median of past windows in the baseline (shaded grey = before the baseline). '
                 'Gold: recent window; black bar: its value; green dotted: value expected from its PWV.', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=95)
    plt.close(fig)


def fig_daily(groups, r0, end, out):
    ps = list(groups)
    fig, axes = plt.subplots(len(ps) + 1, 1, figsize=(14, 2.3 * (len(ps) + 1)), sharex=True, squeeze=False)
    cats = [('archived', '#2ca02c', 'in proc archive'), ('cuts', '#ff7f0e', 'lost: all dets cut'),
            ('no_metadata', '#d62728', 'lost: no metadata'), ('crash', '#7f7f7f', 'lost: crash'),
            ('not_attempted', '#bcbd22', 'lost: not attempted')]
    pw_all = []
    for ax, p in zip(axes[1:, 0], ps):
        g = groups[p]
        g = g[(g['t'] >= r0) & (g['t'] < end)].copy()
        g['day'] = pd.to_datetime(g['t'], unit='s', utc=True).dt.floor('D')
        g['cat'] = np.where(g['archived'] > 0, 'archived',
                            np.where(g['loss'].isin(list(LOSS_STEP) + ['other_step']), 'cuts', g['loss']))
        tab = g.groupby(['day', 'cat']).size().unstack(fill_value=0)
        bottom = np.zeros(len(tab))
        for k, c, lab in cats:
            if k in tab:
                ax.bar(tab.index, tab[k], bottom=bottom, color=c, width=0.85, label=lab)
                bottom += tab[k].to_numpy()
        ax.set_ylabel(f'{p}\ngroups / day')
        ax.grid(alpha=0.3, ls=':', axis='y')
        pw_all.append(g[['t', 'pwv']])
    pw = pd.concat(pw_all).dropna()
    ax0 = axes[0, 0]
    ax0.plot(pd.to_datetime(pw['t'], unit='s', utc=True), pw['pwv'], '.', color='#17becf', ms=3)
    ax0.axhline(2.0, color='k', ls=':', lw=1)
    ax0.set_ylabel('APEX PWV\nper obs [mm]')
    ax0.grid(alpha=0.3, ls=':')
    axes[1, 0].legend(ncol=5, fontsize=8.5, loc='upper left', bbox_to_anchor=(0, 1.32))
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    axes[-1, 0].set_xlim(pd.Timestamp(r0, unit='s', tz='UTC'), pd.Timestamp(end, unit='s', tz='UTC'))
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def fig_wafers(wz, out):
    if not wz:
        return False
    df = pd.DataFrame([w for w in wz if w['metric'] in WAFER_METRICS])
    if df.empty:
        return False
    df['col'] = df['platform'] + ' ' + df['band']
    cols = list(dict.fromkeys(df['col']))
    fig, axes = plt.subplots(1, len(cols), figsize=(3.3 * len(cols), 4.4), squeeze=False)
    cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#eeeeee')
    short = {'archive_frac': 'archived', 'yield': 'yield', 'lost_noise': 'lost:noise',
             'cut_detcal_nan_cuts': 'cut:detcal_nan', 'flag_total': 'flagged', 'wn_Q': 'wn Q'}
    for ax, c in zip(axes[0], cols):
        d = df[df['col'] == c]
        wafers = sorted(d['wafer'].unique(), key=lambda w: int(w[2:]))
        z = np.full((len(wafers), len(WAFER_METRICS)), np.nan)
        for _, r in d.iterrows():
            zz = zkey(r.to_dict())
            if np.isfinite(zz):
                z[wafers.index(r['wafer']), WAFER_METRICS.index(r['metric'])] = DIRECTION[r['metric']] * zz
        ax.imshow(np.clip(z, -6, 6), cmap=cmap, vmin=-6, vmax=6, aspect='auto')
        for i in range(len(wafers)):
            for j in range(len(WAFER_METRICS)):
                if np.isfinite(z[i, j]):
                    ax.text(j, i, f'{z[i, j]:+.1f}', ha='center', va='center', fontsize=8)
        ax.set_xticks(range(len(WAFER_METRICS)), [short[m] for m in WAFER_METRICS], rotation=45, ha='right', fontsize=9)
        ax.set_yticks(range(len(wafers)), wafers)
        ax.set_title(c, fontsize=11)
    fig.suptitle("Per wafer, after matching PWV: recent window vs that wafer's own past windows (red = worse)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return True


# ------------------------------------------------------------------ report

def line(x):
    m = x['metric']
    s = (f'{x["platform"]} {x["band"]} – {html.escape(x["label"])}: {fmt_val(m, x["recent"])} '
         f'(past windows: median {fmt_val(m, x["hist_med"])}, 5–95% {fmt_val(m, x["hist_p05"])}–{fmt_val(m, x["hist_p95"])})')
    if np.isfinite(x.get('expected_at_pwv', np.nan)):
        s += f'; expected from PWV {fmt_val(m, x["expected_at_pwv"])}, z = {x["z_adj"]:+.1f}'
    else:
        s += f'; z = {x["z_raw"]:+.1f}'
    return s


def write_html(meta, results, beyond, weather, watch, wafer_anoms, figs, out):
    E = html.escape
    style = ('body{font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:1040px;margin:40px auto;padding:0 24px;'
             'line-height:1.55;color:#172B4D}h2{font-size:23px;margin-top:36px;border-bottom:2px solid #DFE1E6;padding-bottom:6px}'
             'h3{font-size:19px;margin-top:28px}table{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px}'
             'th,td{border:1px solid #DFE1E6;padding:7px 10px;text-align:left;vertical-align:top}th{background:#F4F5F7}'
             'code{background:#F4F5F7;padding:1px 4px;border-radius:3px}'
             '.fig{background:#FFFAE6;border:2px dashed #FF991F;padding:16px;color:#7A4B00;font-size:15px}')
    L = [f'<!doctype html><html><head><meta charset="utf-8"><title>SAT recent data check</title><style>{style}</style></head><body>',
         f'<p># SAT data check: {meta["recent_start"]} to {meta["end"]}</p>',
         f'<p>The last {meta["recent_days"]:g} days of data in the ISO-SAT v4 260702 archives, compared with every earlier '
         f'{meta["recent_days"]:g}-day window since the current calibration products started (satp1 and satp3 from 2026-01-08, '
         f'all of satp2). Last group: {", ".join(f"{p} {v}" for p, v in meta["last_group"].items())}. '
         f'Generated {meta["generated"]} by <code>sat_recent_vs_history.py</code>.</p>',
         '<h2>1. Summary</h2>']
    if beyond:
        L.append('<p><strong>Worse than usual even after matching the weather (|z| ≥ 3):</strong></p><ul>'
                 + ''.join(f'<li>{line(x)}</li>' for x in beyond) + '</ul>')
    else:
        L.append('<p><strong>Nothing is worse than usual once the weather is matched.</strong></p>')
    if weather:
        L.append('<p>Worse than usual, but explained by the PWV in this window: '
                 + '; '.join(f'{x["platform"]} {x["band"]} {E(x["label"])} {fmt_val(x["metric"], x["recent"])} '
                             f'(expected {fmt_val(x["metric"], x.get("expected_at_pwv"))})' for x in weather) + '.</p>')
    if watch:
        L.append('<p>Worth watching (2 ≤ z &lt; 3): '
                 + '; '.join(f'{x["platform"]} {x["band"]} {E(x["label"])} {fmt_val(x["metric"], x["recent"])}' for x in watch) + '.</p>')
    if wafer_anoms:
        L.append('<p>Single wafers worse than their own history after matching PWV: '
                 + '; '.join(f'{w["platform"]} {w["band"]} {w["wafer"]} {E(LABEL[w["metric"]])} {fmt_val(w["metric"], w["recent"])} '
                             f'(z {zkey(w):+.1f})' for w in wafer_anoms[:15]) + '.</p>')
    L.append(f'<p class="fig"><strong>[ FIGURE {figs["heatmap"]} ]</strong><br>Every metric for every platform and band. '
             'Left: the recent value against the median of past windows (in brackets). Right: after matching PWV '
             '(in brackets: the value the past data predict for this window\'s PWV). Red is worse than usual.</p>')
    L.append('<h2>2. Key numbers</h2><table><tr><th>Platform – band</th><th>Groups</th><th>Observing h/week</th>'
             '<th>Reach archive</th><th>Final dets / 860</th><th>Samples flagged</th><th>White noise Q</th><th>PWV</th></tr>')
    for p, r in results.items():
        for b, e in r.items():
            def c(m):
                x = e.get(m, {})
                return f'{fmt_val(m, x.get("recent"))} <small>({fmt_val(m, x.get("hist_med"))})</small>'
            L.append(f'<tr><td>{p} – {b}</td><td>{e["_n_recent_groups"]}</td><td>{c("obs_hours")}</td><td>{c("archive_frac")}</td>'
                     f'<td>{c("yield")}</td><td>{c("flag_total")}</td><td>{c("wn_Q")}</td><td>{c("pwv")}</td></tr>')
    L.append('</table><p>In brackets: median over past windows. White noise is the typical per-group median in stats-DB units ×10⁶.</p>')
    L.append(f'<h3>Dry conditions only (APEX PWV &lt; {DRY_PWV:g} mm)</h3><table><tr><th>Platform – band</th><th>Groups</th>'
             + ''.join(f'<th>{E(LABEL[m])}</th>' for m in DRY_METRICS) + '</tr>')
    for p, r in results.items():
        for b, e in r.items():
            d = e['_dry']
            L.append(f'<tr><td>{p} – {b}</td><td>{d["recent"]["n"]} <small>({d["baseline"]["n"]})</small></td>'
                     + ''.join(f'<td>{fmt_val(m, d["recent"][m])} <small>({fmt_val(m, d["baseline"][m])})</small></td>'
                               for m in DRY_METRICS) + '</tr>')
    L.append('</table><p>Recent window, with the baseline at the same PWV in brackets. If a metric is still worse here, '
             'the weather does not explain it.</p>')
    L.append(f'<p class="fig"><strong>[ FIGURE {figs["daily"]} ]</strong><br>Per day in the window: APEX PWV for each observation, '
             'and groups by outcome for each platform.</p>')
    L.append(f'<p class="fig"><strong>[ FIGURE {figs["series"]} ]</strong><br>Weekly values over the last 14 months against the '
             'baseline median, with the recent window and its PWV expectation.</p>')
    if figs.get('wafers'):
        L.append(f'<p class="fig"><strong>[ FIGURE {figs["wafers"]} ]</strong><br>Per wafer, after matching PWV.</p>')
    L.append('<h2>Method</h2><ul>'
             '<li>Groups are the obsdb\'s expected (obs, wafer, band) groups; loss reasons come from the preprocessing logs.</li>'
             '<li>Each metric is evaluated for the recent window and for every earlier window of the same length, stepped by 7 days, '
             'from the start of the baseline. z = (recent − median) / (1.4826 × MAD) over those windows.</li>'
             '<li>PWV matching: the baseline\'s mean of each metric in APEX PWV bins (0.5–4 mm), weighted by each window\'s own '
             'PWV mix, gives an expected value; the score is computed on (value − expected).</li>'
             '<li>Detector cuts are summed by step name, as a fraction of 860 per wafer. Sample flags are flagged ÷ total_samples.</li></ul>'
             '</body></html>')
    open(out, 'w').write('\n'.join(L))


# ------------------------------------------------------------------ main

def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--platforms', nargs='+', default=list(PLATFORMS))
    ap.add_argument('--recent-days', type=float, default=30)
    ap.add_argument('--end', help='YYYY-MM-DD, exclusive; default: the day after the newest group in the DBs')
    ap.add_argument('--db-template', default=CUTS + '/{p}_260702/databases/iso_v4_{p}_260702.sqlite')
    ap.add_argument('--outdir')
    ap.add_argument('--html')
    args = ap.parse_args()

    if args.end:
        end = ts(args.end)
    else:
        last = max(sqlite3.connect(f'file:{args.db_template.format(p=p)}?mode=ro', uri=True)
                   .execute('select max(timestamp) from obs').fetchone()[0] for p in args.platforms)
        end = ts(iso(last)) + DAY
    L = args.recent_days * DAY
    r0 = end - L
    tag = f'{iso(end - DAY)}_{int(args.recent_days)}d'
    outdir = args.outdir or f'{CUTS}/recent_vs_history/{tag}'
    os.makedirs(outdir, exist_ok=True)

    meta = dict(end=iso(end - DAY), recent_start=iso(r0), recent_days=args.recent_days,
                generated=dt.datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC'), last_group={}, dropped_placeholder_rows={})
    results, weekly, groups, wafers = {}, {}, {}, []
    for p in args.platforms:
        st, od, n_drop = build(p, end, args.db_template)
        meta['last_group'][p] = iso(st['t'].max())
        meta['dropped_placeholder_rows'][p] = n_drop
        results[p], weekly[p], wz = analyse(p, st, od, r0, end, L)
        wafers += wz
        groups[p] = st
        print(f'{p}: {len(st)} expected groups ({n_drop} placeholder rows dropped), last {iso(st["t"].max())}, '
              f'recent {int(((st["t"] >= r0) & (st["t"] < end)).sum())}')

    figs = {'heatmap': f'sat_recent_heatmap_{tag}.png', 'series': f'sat_recent_series_{tag}.png',
            'daily': f'sat_recent_daily_{tag}.png', 'wafers': f'sat_recent_wafers_{tag}.png'}
    fig_heatmap(results, f'{outdir}/{figs["heatmap"]}',
                f'SAT, last {args.recent_days:g} days ({meta["recent_start"]} to {meta["end"]}) against past {args.recent_days:g}-day windows')
    fig_series(results, weekly, r0, end, f'{outdir}/{figs["series"]}')
    fig_daily(groups, r0, end, f'{outdir}/{figs["daily"]}')
    wafer_anoms = sorted([w for w in wafers if DIRECTION[w['metric']] * zkey(w) >= Z_ANOM], key=lambda w: -abs(zkey(w)))
    if not fig_wafers(wafers, f'{outdir}/{figs["wafers"]}'):
        figs.pop('wafers')
    beyond, weather, watch = classify(results)
    summary = dict(meta=meta, results=results, beyond=beyond, weather=weather, watch=watch,
                   wafer_anomalies=wafer_anoms, wafers=wafers, figures=figs)
    json.dump(clean(summary), open(f'{outdir}/metrics_{tag}.json', 'w'), indent=1)
    for p in weekly:
        for b, wk in weekly[p].items():
            wk.to_csv(f'{outdir}/weekly_{p}_{b}.csv')
    html_out = args.html or f'{outdir}/CONFLUENCE_PASTE_sat_recent_{tag}.html'
    write_html(meta, results, beyond, weather, watch, wafer_anoms, figs, html_out)
    print(f'{len(beyond)} beyond weather, {len(weather)} explained by PWV, {len(watch)} to watch, '
          f'{len(wafer_anoms)} wafer anomalies -> {outdir}')
    for tagname, lst in [('BEYOND', beyond), ('weather', weather), ('watch', watch)]:
        for x in lst:
            print(f'  {tagname:7s} {line(x)}')
    for w in wafer_anoms:
        print(f'  wafer   {w["platform"]} {w["band"]} {w["wafer"]} {w["metric"]}: {fmt_val(w["metric"], w["recent"])} '
              f'(hist {fmt_val(w["metric"], w["hist_med"])}, exp {fmt_val(w["metric"], w.get("expected_at_pwv"))}, z {zkey(w):+.1f})')


if __name__ == '__main__':
    main()
