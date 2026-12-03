#!/usr/bin/env python3
"""Weekly / monthly LAT data-quality reports: the lat_20261130 page's quantities, this interval vs history.

LAT version of tiger/202601_v4/sat_quality_reports.py (render step), with the same sections, metric catalogue,
statistics, status rules, headline, range bars, figures and index pages, built on lat_full_common.load() so every
number uses the data-summary page's definitions. What differs, and why:

  * scopes: 'combined' (all tubes, one column per band; compact table, as the SATs' combined view) and each optics
    tube (its own bands; full table with range bars, as a single SAT)
  * an "observation" is a scan in the combined view (tube-obs starting within 300 s; time = union of its tube-obs)
    and a tube-obs in a tube view
  * noise in relcal-pW (aW sqrt(s); the context has no abscal), so no K_CMB NET, map depth or NET targets; the
    per-detector NET-equivalent is the median over groups with > 10 detectors of the group-median white noise / sqrt2,
    the array NET-equivalent per observation is 1/sqrt(sum N_final / NETeq_med^2) without near-zero-noise groups
  * single-layer archive (no init -> proc stage); loss reasons from the archive's errlog.txt
  * sample flags = flagged / total_samples (the page's definition)
  * detector fractions per UFM use 860 detectors per UFM and band; LF (o6) has no designed count, so its cut rows
    are fractions of its starting detectors and it has no yield or mapping efficiency
  * mapping efficiency has no PWV expectation (the SAT reports fit it linearly in PWV; for the LAT it follows
    downtime more than weather and the fit extrapolated to 31% for f090 in October 2026, usual 18%)
  * no focal-plane detector-hours map (needs a per-detector build step that does not exist for the LAT yet)
  * the last interval may be partial (data end 2026-11-20 19:30 UTC); it is labelled so
  * the combined view also has a tube grid (worst status per tube and band)

Every number is shown as: this interval | usual range (median, 25-75% and 10-90% of every earlier window of the same
length since the ASO start, 2026-04-26 14:30 UTC, stepped by a week, with a normal amount of data) | expected at this
interval's PWV | status (normal / weather / worse / better / watch).

Output (layout of sotodlib site_pipeline/generate_reports.py, as the SAT reports):
  <root>/index.html, <root>/<scope>/{index.html,manifest.json},
  <root>/<scope>/<weekly|monthly>/<YYYYMMDD>_<YYYYMMDD>/{report.html,data.json}

Run under srun (reads the stats DB): python lat_quality_reports.py [--root DIR] [--scopes ...] [--nproc N]
"""
import argparse
import collections
import datetime as dt
import json
import multiprocessing as mp
import os
import re
import sqlite3

import numpy as np
import pandas as pd
from jinja2 import Template

import lat_full_common as C

ROOT = f'{C.QUACK}/quality_reports'
PLOTLY_JS = 'https://cdn.plot.ly/plotly-2.35.2.min.js'
DAY = 86400.0
WEEK = 7 * DAY
UTC = dt.timezone.utc
BASE = C.ASO_START
DATA_END = C.ERAS['aso'][1]
NPER = float(C.NPER_UFM)
FS = C.FS
MIN_DATA_FRAC = 0.5          # past windows with less than this fraction of the usual data volume are not "usual"
MIN_GROUPS_ANOM = 300        # fewer groups than this in the interval: a departure is 'watch', not 'worse'
DRY_PWV = C.DRY_PWV
DRY_MIN_OBS = 3
PWV_MAX = 4.0
EXP_BINS = np.array(C.PWV_BINS, float)                 # expectation bins (sat_recent_vs_history.PWV_BINS)
PLOT_BINS = [0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
LOG_METRICS = {'wn_T'}
NO_DESIGNED = {'f030', 'f040'}
TWO = ['#1f77b4', '#d62728']
BAND_COL = {'f090': '#1f77b4', 'f150': '#d62728', 'f220': '#2ca02c', 'f280': '#9467bd', 'f030': '#8c564b', 'f040': '#e377c2'}
TUBE_PAL = ['#0052CC', '#00875A', '#DE350B', '#6554C0', '#FF8B00', '#00B8D9', '#36B37E', '#FF5630', '#8777D9',
            '#2684FF', '#57D9A3', '#FFAB00', '#998DD9']
LOSS = [('no_metadata', 'LoaderError: no metadata'), ('glitches', '<code>glitches</code>'),
        ('calibrate', '<code>relcal missing_factor</code>'), ('trends', '<code>trends</code>'),
        ('det_bias_flags', '<code>det_bias_flags</code>'), ('detcal_nan_cuts', '<code>detcal_nan_cuts</code>'),
        ('jumps', '<code>jumps</code>'), ('other_step', 'other steps'), ('crash', 'crash'),
        ('not_attempted', 'not attempted / not in errlog')]
FLAG_KEYS = [('turnaround_flags', 'turnaround'), ('glitches', 'glitches'), ('acu_drops', 'acu_drops'),
             ('smurfgaps', 'smurfgaps'), ('source_flags', 'source'), ('jumps_2pi', 'jumps (2pi)'), ('jumps_slow', 'jumps (slow)')]
OBS_TIME_FAMILY = ['obs_count', 'obs_hours', 'duty', 'det_hours_acq', 'det_hours_ret', 'loading_obs', 'obs_eff_curve1',
                   'obs_eff_curve2', 'obs_eff_curve3']
# expected at PWV from a linear fit over the history windows' median PWV (SAT: the wiki series yield, NET, array NET);
# also observing-efficiency curves 2-3, which contain the PWV cut itself (the SAT reports give them no expectation, so a
# wet week shows as 'worse' there)
LINFIT = {'yield', 'net', 'anet', 'obs_eff_curve2', 'obs_eff_curve3'}
NO_PWV = {'obs_count', 'obs_hours', 'duty', 'start_frac', 'lost_no_metadata', 'lost_crash', 'lost_not_attempted',
          'filt_pwv', 'flag_turnaround_flags', 'flag_smurfgaps', 'flag_acu_drops', 'pwv', 'det_hours_acq', 'loading_obs'}
SECTIONS = [('1.1', 'Dataset coverage'), ('1.2', 'Top-level statistics'), ('2.1', 'Attrition'),
            ('2.1a', 'Why groups never reached the archive (share of expected groups)'),
            ('2.1b', 'The PWV and detector-count filter'), ('2.2', 'Detector-level cuts (fraction of 860 per UFM)'),
            ('2.2a', 'Cut steps'), ('2.3', 'Sample flags'), ('2.4', 'Efficiency and retention'),
            ('3', 'Noise (relcal-pW)'), ('5', 'Weather')]
APEX_T, APEX_P = np.zeros(0), np.zeros(0)
M, MLAB, MDIR, MUNIT, MSRC, CUT_STEPS = [], {}, {}, {}, {}, []


def build_catalogue(cut_steps):
    """key, label, section, source, direction (+1: higher is worse), unit. Sources: 'group' (pooled over groups,
    sum(w v) / sum(w)), 'unit' (per observation, then over observations), 'net' (median over groups), 'dry',
    'cal' (per calendar time), 'obs' (observations of the scope, the same for every band)."""
    global M, MLAB, MDIR, MUNIT, MSRC, CUT_STEPS
    CUT_STEPS = cut_steps
    M = [
        ('obs_count', 'CMB observations / week', '1.1', 'obs', -1, 'n'),
        ('obs_hours', 'Data acquired (h / week)', '1.1', 'obs', -1, 'h'),
        ('duty', 'Duty cycle', '1.1', 'obs', -1, '%'),
        ('yield', 'Detector yield', '1.2', 'unit', -1, 'frac%'),
        ('map_eff', 'Mapping efficiency', '1.2', 'cal', -1, '%'),
        ('net', 'Per-detector NET-equivalent [aW√s]', '1.2', 'net', +1, 'f1'),
        ('anet', 'Array NET-equivalent [aW√s]', '1.2', 'unit', +1, 'f3'),
        ('flag_total', 'Samples flagged', '1.2', 'group', +1, 'frac%'),
        ('archive_frac', 'Reached archive', '2.1', 'group', -1, 'frac%'),
        ('obs_all_lost', 'Tube-obs with every group of the band lost', '2.1', 'group', +1, 'frac%')]
    M += [(f'lost_{k}', lab, '2.1a', 'group', +1, 'frac%') for k, lab in LOSS]
    M += [('filt_any', 'Excluded by PWV &lt; 2 mm and N_dets &gt; 10', '2.1b', 'group', +1, 'frac%'),
          ('filt_pwv', '… of which PWV ≥ 2 mm', '2.1b', 'group', 0, 'frac%'),
          ('filt_dets', '… of which N_dets ≤ 10', '2.1b', 'group', +1, 'frac%'),
          ('start_frac', 'Starting', '2.2', 'group', -1, 'frac%'),
          ('total_cut', 'Total cut', '2.2', 'group', +1, 'frac%'),
          ('yield_g', 'Final yield (per UFM)', '2.2', 'group', -1, 'frac%')]
    M += [(f'cut_{i}', f'<code>{lab}</code>', '2.2a', 'group', +1, 'frac%') for i, lab in cut_steps]
    M += [(f'flag_{f}', f'<code>{lab}</code>', '2.3', 'group', +1, 'frac%') for f, lab in FLAG_KEYS]
    M += [('obs_eff_curve1', 'Observing efficiency: all CMB obs with detectors', '2.4', 'cal', -1, '%'),
          ('obs_eff_curve2', '… + PWV &lt; 2, N_dets &gt; 10', '2.4', 'cal', -1, '%'),
          ('obs_eff_curve3', '… + excluding flagged samples', '2.4', 'cal', -1, '%'),
          ('preproc_eff', 'Preprocessing efficiency (all groups)', '2.4', 'group', -1, 'frac%'),
          ('preproc_eff_arch', '… archived groups only', '2.4', 'group', -1, 'frac%'),
          ('loading_obs', 'Loading × observing', '2.4', 'cal', -1, 'frac%'),
          ('retention', 'Data retention (det-hours retained / acquired)', '2.4', 'group', -1, 'frac%'),
          ('det_hours_acq', 'Detector-hours acquired / week', '2.4', 'cal', -1, 'k'),
          ('det_hours_ret', 'Detector-hours retained / week', '2.4', 'cal', -1, 'k'),
          ('net_dry', 'Per-detector NET-equivalent, dry obs (PWV &lt; 2 mm) [aW√s]', '3', 'dry', +1, 'f1'),
          ('yield_dry', 'Detector yield, dry obs (PWV &lt; 2 mm)', '3', 'dry', -1, 'frac%'),
          ('wn_T', 'White noise T (group median) [aW/√Hz]', '3', 'group', +1, 'f1'),
          ('pwv', 'APEX PWV during CMB obs [mm]', '5', 'obs', 0, 'f2')]
    MLAB = {k: l for k, l, *_ in M}
    MDIR = {k: d for k, _, _, _, d, _ in M}
    MUNIT = {k: u for k, *_, u in M}
    MSRC = {k: s for k, _, _, s, _, _ in M}


def iso(t, fmt='%Y-%m-%d'):
    return dt.datetime.fromtimestamp(float(t), UTC).strftime(fmt)


def d8(t):
    return iso(t, '%Y%m%d')


def sunday(t):
    t = np.asarray(t, float)
    d = np.floor(t / DAY)
    return (d - (d + 4) % 7) * DAY                     # 1970-01-04 was a Sunday


def _day(z):
    return np.floor(np.asarray(z, float) / DAY) * DAY + DAY / 2


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(x) for x in o]
    if isinstance(o, np.ndarray):
        return [clean(x) for x in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.str_):
        return str(o)
    return o


def floor_of(m):
    if m in LOG_METRICS:
        return 0.02           # 2% in log space
    if m == 'obs_hours':
        return 2.0
    if m == 'pwv':
        return 0.05
    return 0.002              # 0.2 percentage points


def out_value(m, x):
    return float(np.exp(x)) if (m in LOG_METRICS and np.isfinite(x)) else float(x)


def fmt(k, v):
    if v is None or not np.isfinite(v):
        return '–'
    u = MUNIT.get(k, 'f2')
    if u == 'frac%':
        return f'{100 * v:.1f}%' if abs(v) >= 0.001 or v == 0 else f'{100 * v:.2f}%'
    if u == '%':
        return f'{v:.1f}%'
    if u in ('n', 'h'):
        return f'{v:.0f}'
    if u == 'k':
        return f'{v / 1000:.0f}k'
    if u == 'mhz':
        return f'{v * 1e3:.0f}'
    if u == 'f1':
        return f'{v:.1f}'
    if u == 'f3':
        return f'{v:.3f}'
    return f'{v:.2f}'


# ================================================================== per-scope data

class Scope:
    """One scope (combined or a tube): its observations, and per band the group arrays (metric -> (v, w)) and the
    per-observation sums."""

    def __init__(self, name, D, rows, bands, ndes_month, loaded, loss_of, ufm_of):
        info = D['info']
        self.name, self.bands, self.ndes_month = name, bands, ndes_month
        self.combined = name == 'combined'
        self.ufm_of = ufm_of
        self.color = '#172B4D'
        # ---- observations of the scope (scan in combined, tube-obs in a tube)
        ids = [o for o in D['ids'] if self.combined or info[o][2] == name]
        key = (lambda o: D['scan_of'][o]) if self.combined else (lambda o: o)
        U = {}
        for o in ids:
            u = U.setdefault(key(o), dict(t=info[o][0], iv=[], members=set()))
            u['t'] = min(u['t'], info[o][0])
            u['iv'].append((info[o][0], info[o][1]))
            u['members'].update([info[o][2]] if self.combined else
                                [s.strip() for s in (info[o][4] or '').split(',') if s.strip()])
        keys = sorted(U, key=lambda k: U[k]['t'])
        self.kidx = {k: i for i, k in enumerate(keys)}
        self.ot = np.array([U[k]['t'] for k in keys], float)
        self.odur = np.array([C.union_seconds(U[k]['iv']) for k in keys], float)
        self.opwv = np.array([(D['scan_pwv'].get(k) if self.combined else D['pwv'].get(k)) for k in keys], float)
        self.omem = [U[k]['members'] for k in keys]
        self.members = sorted({m for s in self.omem for m in s})
        # ---- per band
        self.G, self.A, self.UB, self.PB = {}, {}, {}, {}
        for b in bands:
            R = sorted((r for r in rows if r['b'] == b), key=lambda r: r['t'])
            n = len(R)
            g = dict(t=np.array([r['t'] for r in R], float), ok=np.array([r['ok'] for r in R], bool),
                     n0=np.array([r['n0'] for r in R], float), nf=np.array([r['nf'] for r in R], float),
                     ts=np.array([r['ts'] for r in R], float), dur=np.array([r['dur'] for r in R], float),
                     pwv=np.array([r['pwv'] if r['pwv'] is not None else np.nan for r in R], float),
                     wn=np.array([r['wn'] * C.TO_AW if (r['wn'] and r['wn'] > 0) else np.nan for r in R], float),
                     fk=np.array([r['fk'] if (r['fk'] and r['fk'] > 0) else np.nan for r in R], float),
                     uidx=np.array([self.kidx[key(r['o'])] for r in R], int),
                     wafer=np.array([(f"{r['tube']} {r['w']}" if self.combined else r['w']) for r in R]),
                     loss=np.array([loss_of.get((r['o'], r['w'], r['b']), 'archived') for r in R]))
            flv = np.array([r['fl'] for r in R], float).reshape(n, len(C.FLAGS))
            nd = np.array([np.nan_to_num(r['nd']) for r in R], float).reshape(n, -1)
            g['fl'] = flv.sum(axis=1)
            g['net'] = g['wn'] / np.sqrt(2)
            g['good'] = g['ok'] & (g['nf'] > 10)
            ok, good = g['ok'], g['good']
            okw = ok.astype(float)
            one = np.ones(n)
            designed = b not in NO_DESIGNED
            g['map_s'] = np.where(good, (g['ts'] - g['fl']) / FS, 0.0)
            g['ret_s'] = np.where(ok, (g['ts'] - g['fl']) / FS, 0.0)
            g['acq_s'] = np.where(ok, g['n0'] * g['dur'], 0.0)
            g['ld_s'] = np.array([(loaded.get((r['o'], r['w'], r['b'])) or 0) * r['dur'] for r in R], float)
            A = {'archive_frac': (okw, one)}
            for k, _ in LOSS:
                A[f'lost_{k}'] = ((g['loss'] == k).astype(float), one)
            anyok = collections.defaultdict(bool)
            nb = collections.defaultdict(float)
            for r in R:
                anyok[r['o']] |= r['ok']
                nb[r['o']] += r['nf'] if r['ok'] else 0.0
            A['obs_all_lost'] = (np.array([not anyok[r['o']] for r in R], float), one)
            fp = np.nan_to_num(g['pwv'], nan=-1) >= DRY_PWV
            fd = np.array([nb[r['o']] <= 10 for r in R], bool)
            A['filt_any'] = ((fp | fd).astype(float), one)
            A['filt_pwv'] = (fp.astype(float), one)
            A['filt_dets'] = (fd.astype(float), one)
            if designed:
                A['start_frac'] = (np.where(ok, g['n0'], 0) / NPER, okw)
                A['yield_g'] = (np.where(ok, g['nf'], 0) / NPER, okw)
                A['total_cut'] = (np.where(ok, g['n0'] - g['nf'], 0) / NPER, okw)
            den = np.full(n, NPER) if designed else np.maximum(g['n0'], 1)
            cw = okw if designed else okw * (g['n0'] > 0)
            for i, _ in CUT_STEPS:
                A[f'cut_{i}'] = (np.where(ok, np.maximum(nd[:, i - 1] - nd[:, i], 0), 0) / den, cw)
            tsw = np.where(ok & (g['ts'] > 0), g['ts'], 0.0)
            tsd = np.where(g['ts'] > 0, g['ts'], 1.0)
            A['flag_total'] = (g['fl'] / tsd, tsw)
            for f, _ in FLAG_KEYS:
                A[f'flag_{f}'] = (flv[:, C.FLAGS.index(f)] / tsd, tsw)
            ld = g['ld_s']
            A['preproc_eff'] = (g['map_s'] / np.where(ld > 0, ld, 1), ld)
            A['preproc_eff_arch'] = (g['map_s'] / np.where(ld > 0, ld, 1), ld * ok)
            A['retention'] = (g['ret_s'] / np.where(g['acq_s'] > 0, g['acq_s'], 1), g['acq_s'])
            for k, x in (('wn_T', g['wn']),):
                m = ok & np.isfinite(x) & (x > 0)
                A[k] = (np.where(m, np.log(np.where(m, x, 1.0)), 0), m.astype(float))
            self.G[b], self.A[b] = g, A
            self.PB[b] = np.digitize(np.nan_to_num(g['pwv'], nan=-1), EXP_BINS) - 1
            # per observation sums for this band
            S = {}
            for i, r in enumerate(R):
                s = S.setdefault(g['uidx'][i], dict(iv=set(), nf=0., fin10=0., ts=0., fl=0., inv=0., nets=[]))
                s['iv'].add((r['t'], r['t'] + r['dur']))
                if ok[i]:
                    s['nf'] += r['nf']
                    s['ts'] += r['ts']
                    s['fl'] += g['fl'][i]
                if good[i] and np.isfinite(g['net'][i]):
                    s['fin10'] += r['nf']
                    s['nets'].append(g['net'][i])
                    if not r['lowmed']:
                        s['inv'] += r['nf'] / g['net'][i] ** 2
            idx = np.array(sorted(S, key=lambda u: self.ot[u]), int)
            ut = self.ot[idx] if len(idx) else np.zeros(0)
            self.UB[b] = dict(
                idx=idx, t=ut, dur=np.array([C.union_seconds(list(S[u]['iv'])) for u in idx], float),
                nf=np.array([S[u]['nf'] for u in idx], float), fin10=np.array([S[u]['fin10'] for u in idx], float),
                unflag=np.array([1 - S[u]['fl'] / S[u]['ts'] if S[u]['ts'] else 0. for u in idx], float),
                pwv=self.opwv[idx] if len(idx) else np.zeros(0),
                inv=np.array([S[u]['inv'] for u in idx], float),
                netmed=np.array([np.median(S[u]['nets']) if S[u]['nets'] else np.nan for u in idx], float),
                ndes=np.array([ndes_month.get((C.month_key(t), b), 0) for t in ut], float))
        self._c = {}

    # ------------------------------------------------------------ window values
    def designed_seconds(self, b, a0, a1):
        tot, t = 0.0, a0
        while t < a1:
            m = C.month_start(t)
            nxt = C.utc(m.year + (m.month == 12), m.month % 12 + 1, 1).timestamp()
            tot += self.ndes_month.get((m.strftime('%Y-%m'), b), 0) * (min(a1, nxt) - t)
            t = nxt
        return tot

    def mu_of(self, b, k, a0):
        """Per-group expected value: the baseline's [BASE, a0) weighted mean in the group's PWV bin, if the bin has
        >= 20 groups, else the baseline's overall mean (sat_recent_vs_history.pwv_expectation)."""
        v, w = self.A[b][k]
        t, pb = self.G[b]['t'], self.PB[b]
        base = (t >= BASE) & (t < a0)
        good = pb >= 0
        W0 = (w * base).sum()
        glob = (w * v * base).sum() / W0 if W0 > 0 else np.nan
        nb = len(EXP_BINS) - 1
        pc = np.clip(pb, 0, nb - 1)
        sel = base & good
        Wk = np.bincount(pc[sel], w[sel], minlength=nb)
        Vk = np.bincount(pc[sel], (w * v)[sel], minlength=nb)
        Nk = np.bincount(pc[sel], minlength=nb)
        use = (Wk > 0) & (Nk >= 20)
        val = np.where(use, Vk / np.where(Wk > 0, Wk, 1), glob)
        return np.where(good, val[pc], glob)

    def gval(self, b, k, a0, a1, mu=None):
        v, w = self.A[b][k]
        i0, i1 = np.searchsorted(self.G[b]['t'], [a0, a1])
        ww = w[i0:i1]
        W = ww.sum()
        if W <= 0:
            return np.nan, np.nan, 0
        val = (ww * v[i0:i1]).sum() / W
        exp = (ww * mu[i0:i1]).sum() / W if mu is not None else np.nan
        return out_value(k, val), (out_value(k, exp) if mu is not None else np.nan), int((ww > 0).sum())

    def n_groups(self, b, a0, a1):
        i0, i1 = np.searchsorted(self.G[b]['t'], [a0, a1])
        return int(i1 - i0)

    def wval(self, b, k, a0, a1):
        """(value, n) of a non-pooled metric over [a0, a1)."""
        ck = (b if MSRC[k] != 'obs' else None, k, a0, a1)
        if ck in self._c:
            return self._c[ck]
        src = MSRC[k]
        L = a1 - a0
        out = (np.nan, 0)
        if src == 'obs':
            i0, i1 = np.searchsorted(self.ot, [a0, a1])
            n = int(i1 - i0)
            if k == 'obs_count':
                out = (n / (L / WEEK), n)
            elif k == 'obs_hours':
                out = (self.odur[i0:i1].sum() / 3600 / (L / WEEK), n)
            elif k == 'duty':
                out = (100 * self.odur[i0:i1].sum() / L, n)
            elif k == 'pwv':
                x = self.opwv[i0:i1]
                out = (float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan, n)
        elif b in self.UB:
            U, g = self.UB[b], self.G[b]
            j0, j1 = np.searchsorted(U['t'], [a0, a1])
            u = slice(j0, j1)
            i0, i1 = np.searchsorted(g['t'], [a0, a1])
            s = slice(i0, i1)
            dry = U['pwv'][u] < DRY_PWV
            if k in ('yield', 'yield_dry'):
                if b not in NO_DESIGNED:
                    sel = (U['fin10'][u] > 0) & (U['ndes'][u] > 0)
                    if k == 'yield_dry':
                        sel &= dry
                    if sel.any() and (k == 'yield' or sel.sum() >= DRY_MIN_OBS):
                        out = (float(np.mean(U['fin10'][u][sel] / U['ndes'][u][sel])), int(sel.sum()))
                    else:
                        out = (np.nan, int(sel.sum()))
            elif k == 'anet':
                x = U['inv'][u]
                x = x[x > 0]
                out = (float(np.median(1 / np.sqrt(x))) if len(x) else np.nan, len(x))
            elif k in ('net', 'net_dry'):
                sel = g['good'][s] & np.isfinite(g['net'][s])
                if k == 'net_dry':
                    sel &= g['pwv'][s] < DRY_PWV
                x = g['net'][s][sel]
                ndry = int((dry & (U['fin10'][u] > 0)).sum())
                if k == 'net_dry' and ndry < DRY_MIN_OBS:
                    out = (np.nan, ndry)
                else:
                    out = (float(np.median(x)) if len(x) else np.nan, ndry if k == 'net_dry' else len(x))
            elif k == 'map_eff':
                den = self.designed_seconds(b, a0, a1)
                out = (100 * g['map_s'][s].sum() / den if den else np.nan, i1 - i0)
            elif k == 'loading_obs':
                den = self.designed_seconds(b, a0, a1)
                out = (g['ld_s'][s].sum() / den if den else np.nan, i1 - i0)
            elif k == 'det_hours_acq':
                out = (g['acq_s'][s].sum() / 3600 / (L / WEEK), i1 - i0)
            elif k == 'det_hours_ret':
                out = (g['ret_s'][s].sum() / 3600 / (L / WEEK), i1 - i0)
            elif k.startswith('obs_eff_curve'):
                c1 = U['nf'][u] > 0
                c2 = ~(U['pwv'][u] >= DRY_PWV) & (U['nf'][u] > 10)     # unknown PWV counts as dry (SAT wiki)
                x = {'obs_eff_curve1': U['dur'][u] * c1, 'obs_eff_curve2': U['dur'][u] * c2,
                     'obs_eff_curve3': U['dur'][u] * U['unflag'][u] * c2}[k]
                out = (100 * float(x.sum()) / L, i1 - i0)
        self._c[ck] = out
        return out

    # ------------------------------------------------------------ one interval
    def evaluate(self, a0, a1):
        """{band: {metric: entry}} for [a0, a1) (sat_quality_reports.Platform.evaluate)."""
        L = a1 - a0
        all_starts = np.arange(BASE, a0 - L + 1, WEEK)
        out = {}
        for b in self.bands:
            e = {}
            T = self.G[b]['t']
            n_int = self.n_groups(b, a0, a1)
            cnt = np.searchsorted(T, all_starts + L) - np.searchsorted(T, all_starts)
            ref = np.median(cnt[cnt > 0]) if (cnt > 0).any() else 0
            starts = all_starts[cnt >= max(20, MIN_DATA_FRAC * ref)]
            for k, *_ in M:
                src = MSRC[k]
                if src == 'group':
                    if k not in self.A[b]:
                        continue
                    adj = k not in NO_PWV
                    mu = self.mu_of(b, k, a0) if adj else None
                    rv, rexp, n = self.gval(b, k, a0, a1, mu)
                    hist, res = [], []
                    for s0 in starts:
                        hv, hexp, hn = self.gval(b, k, s0, s0 + L, mu)
                        if hn >= 20:
                            hist.append(hv)
                            if adj:
                                res.append((np.log(hv) - np.log(hexp)) if (k in LOG_METRICS and hv > 0 and hexp > 0) else hv - hexp)
                    rres = ((np.log(rv) - np.log(rexp)) if (k in LOG_METRICS and rv > 0 and rexp > 0) else rv - rexp) if adj else np.nan
                    e[k] = entry(k, rv, hist, rexp if adj else np.nan, res if adj else None, rres, n)
                else:
                    rv, n = self.wval(b, k, a0, a1)
                    hist = [self.wval(b, k, s0, s0 + L)[0] for s0 in starts]
                    if not np.isfinite(rv) and not np.isfinite(np.array(hist, float)).any():
                        continue
                    exp, res, rres = np.nan, None, np.nan
                    if k in LINFIT:
                        hp = np.array([self.wval(b, 'pwv', s0, s0 + L)[0] for s0 in starts])
                        hv = np.array(hist, float)
                        okk = np.isfinite(hp) & np.isfinite(hv)
                        rp = self.wval(b, 'pwv', a0, a1)[0]
                        if okk.sum() >= 8 and np.isfinite(rp) and np.isfinite(rv):
                            c = np.polyfit(hp[okk], hv[okk], 1)
                            exp = float(np.polyval(c, rp))
                            res = list(hv[okk] - np.polyval(c, hp[okk]))
                            rres = rv - exp
                    if src == 'obs':
                        n = None if k in ('obs_count', 'obs_hours', 'duty') else n_int
                    elif src != 'dry':
                        n = n_int
                    e[k] = entry(k, rv, hist, exp, res, rres, n)
                    if k == 'yield_dry':
                        tc = target_check(rv)
                        if tc:
                            e[k]['target'] = tc
            out[b] = e
        return out


def entry(k, rv, hist, exp, res, rres, n):
    hist = np.array([h for h in hist if h is not None and np.isfinite(h)])
    e = dict(value=rv, n=n, n_windows=len(hist), expected=exp)
    if len(hist) >= 5 and np.isfinite(rv):
        q = np.quantile(hist, [0.10, 0.25, 0.5, 0.75, 0.90])
        e.update(p10=float(q[0]), p25=float(q[1]), med=float(q[2]), p75=float(q[3]), p90=float(q[4]))
    if res is not None and len(res) >= 5 and np.isfinite(rres):
        r = np.asarray(res)
        md = np.median(r)
        sd = max(1.4826 * np.median(np.abs(r - md)), floor_of(k if k in LOG_METRICS else 'x'))
        e['z_adj'] = float((rres - md) / sd)
    e['status'] = status(k, e)
    return e


def status(k, e):
    """normal / weather / worse / better / watch (sat_quality_reports.status): a 3-sigma departure from the median
    (robust sigma = IQR / 1.35, with a floor); 'weather' when the PWV-adjusted departure is < 2 sigma."""
    d = MDIR.get(k, 0)
    v = e.get('value')
    if not d or 'p25' not in e or v is None or not np.isfinite(v):
        return 'info'
    floor = floor_of(k) if MUNIT.get(k) == 'frac%' else max(0.02 * abs(e['med']), 1e-12)
    sd = max((e['p75'] - e['p25']) / 1.349, floor)
    z = d * (v - e['med']) / sd
    za = e.get('z_adj')
    za = d * za if za is not None and np.isfinite(za) else None
    few = (e['n'] or 999) < (DRY_MIN_OBS * 3 if MSRC.get(k) == 'dry' else MIN_GROUPS_ANOM)
    e['z'] = float(d * z)
    if z >= 3:
        if za is not None and za < 2:
            return 'weather'
        return 'watch' if few else 'worse'
    if za is not None and za >= 3:
        return 'watch' if few else 'worse'
    if z <= -3:
        return 'better'
    return 'normal'


def target_check(v):
    """Dry-observation yield against the 70% baseline / 80% goal (the page's yield benchmark)."""
    if not np.isfinite(v):
        return None
    if v >= 0.8:
        return dict(word='goal met', cls='pass', baseline=0.7, goal=0.8)
    if v >= 0.7:
        return dict(word='baseline met', cls='pass', baseline=0.7, goal=0.8)
    return dict(word='misses baseline', cls='fail', baseline=0.7, goal=0.8)


# ------------------------------------------------------------------ inline SVG range bars

STATUS = {'normal': ('#1a7f37', 'normal'), 'weather': ('#2166ac', 'weather'), 'worse': ('#b2182b', 'worse'),
          'better': ('#1a7f37', 'better'), 'watch': ('#b35806', 'watch'), 'info': ('#5E6C84', '')}


def bar(k, e):
    """Range bar: box = 25-75% of past windows, whiskers = 10-90%, tick = median, diamond = expected at this PWV,
    dot = this interval."""
    if 'p10' not in e or not np.isfinite(e.get('value', np.nan)):
        return ''
    xs = [e['p10'], e['p90'], e['value']] + ([e['expected']] if np.isfinite(e.get('expected', np.nan)) else [])
    lo, hi = min(xs), max(xs)
    pad = (hi - lo) * 0.08 or abs(hi) * 0.05 or 1e-9
    lo, hi = lo - pad, hi + pad
    X = lambda v: 4 + 152 * (v - lo) / (hi - lo)
    c = STATUS[e['status']][0]
    s = (f'<svg class="rb" width="160" height="16" viewBox="0 0 160 16" role="img"><title>typical {fmt(k, e["p25"])}–{fmt(k, e["p75"])} '
         f'(10–90%: {fmt(k, e["p10"])}–{fmt(k, e["p90"])}), median {fmt(k, e["med"])}; expected here {fmt(k, e.get("expected"))}; '
         f'this interval {fmt(k, e["value"])}</title>'
         f'<line x1="{X(e["p10"]):.1f}" y1="8" x2="{X(e["p90"]):.1f}" y2="8" stroke="#8993A4" stroke-width="1.5"/>'
         f'<rect x="{X(e["p25"]):.1f}" y="4" width="{max(X(e["p75"]) - X(e["p25"]), 1.5):.1f}" height="8" rx="2" fill="#C1C7D0"/>'
         f'<line x1="{X(e["med"]):.1f}" y1="2" x2="{X(e["med"]):.1f}" y2="14" stroke="#42526E" stroke-width="2"/>')
    if np.isfinite(e.get('expected', np.nan)):
        x = X(e['expected'])
        s += f'<path d="M{x:.1f} 3 L{x + 5:.1f} 8 L{x:.1f} 13 L{x - 5:.1f} 8 Z" fill="none" stroke="{c}" stroke-width="1.5"/>'
    s += f'<circle cx="{X(e["value"]):.1f}" cy="8" r="4.5" fill="{c}" stroke="white" stroke-width="1"/></svg>'
    return s


def cell(k, e, show_bar=True):
    st = e.get('status', 'info')
    col, word = STATUS[st]
    usual = f'{fmt(k, e.get("med"))} <small>({fmt(k, e.get("p25"))}–{fmt(k, e.get("p75"))})</small>' if 'med' in e else '–'
    exp = fmt(k, e.get('expected')) if np.isfinite(e.get('expected', np.nan)) else ''
    tag = f'<span class="st st-{st}">{word}</span>' if word else ''
    tc = e.get('target')
    if tc:
        tag += (f' <span class="st st-{tc["cls"]}" title="baseline {fmt(k, tc["baseline"])}, goal {fmt(k, tc["goal"])}">'
                f'{tc["word"]}</span>')
    return dict(value=fmt(k, e.get('value')), usual=usual, exp=exp, bar=bar(k, e) if show_bar else '', tag=tag, status=st)


# ------------------------------------------------------------------ figures (plotly JSON)

def ptime(t):
    return pd.to_datetime(np.asarray(t, float), unit='s', utc=True).strftime('%Y-%m-%d %H:%M').tolist()


def bounded(x, y, lo, hi, name, color, hover_unit, **kw):
    """In-range points plus triangle markers at the axis edge for values outside [lo, hi]."""
    x, y = np.asarray(x), np.asarray(y, float)
    inr = (y >= lo) & (y <= hi)
    tr = [dict(type='scatter', mode=kw.get('mode', 'markers'), x=list(x[inr]), y=[sig(v) for v in y[inr]], name=name,
               marker=dict(color=color, size=kw.get('size', 4)), line=dict(color=color, width=1),
               hovertemplate=f'%{{x}}<br>%{{y:.3g}} {hover_unit}<extra>{name}</extra>')]
    for sel, edge, sym, word in [(y > hi, hi, 'triangle-up', 'above'), (y < lo, lo, 'triangle-down', 'below')]:
        if sel.any():
            tr.append(dict(type='scatter', mode='markers', x=list(x[sel]), y=[edge] * int(sel.sum()), name=f'{name} ({word} axis)',
                           marker=dict(color=color, size=8, symbol=sym), customdata=[round(float(v), 3) for v in y[sel]],
                           hovertemplate=f'%{{x}}<br>%{{customdata}} {hover_unit} ({word} the axis range)<extra>{name}</extra>',
                           showlegend=False))
    return tr


def sig(v):
    return float(f'{float(v):.4g}')


def pack(figs):
    """Shrink the page: a trace's x list of 'YYYY-MM-DD HH:MM' strings becomes {t0, d}: minutes after t0 (decoded in
    the page's script)."""
    for f in figs.values():
        for t in f['data']:
            x = t.get('x')
            if isinstance(x, list) and len(x) >= 20 and all(isinstance(v, str) and len(v) == 16 for v in x):
                m = ((pd.to_datetime(pd.Series(x), utc=True) - pd.Timestamp('1970-01-01', tz='UTC')) // pd.Timedelta(minutes=1)).to_numpy(dtype='int64')
                t['x'] = dict(t0=int(m.min()), d=[int(v) for v in m - m.min()])
    return figs


def scale_of(k):
    u = MUNIT[k]
    return 100.0 if u == 'frac%' else (1e3 if u == 'mhz' else (1e-3 if u == 'k' else 1.0))


def unit_points(sc, b, k, a_from, a1):
    """Per-observation values of a non-pooled metric (empty where there are none)."""
    empty = (np.array([]), np.array([]))
    if MSRC[k] == 'obs':
        if k != 'pwv':
            return empty
        i0, i1 = np.searchsorted(sc.ot, [a_from, a1])
        return sc.ot[i0:i1], sc.opwv[i0:i1]
    U = sc.UB.get(b)
    if U is None:
        return empty
    j0, j1 = np.searchsorted(U['t'], [a_from, a1])
    u = slice(j0, j1)
    t = U['t'][u]
    dry = U['pwv'][u] < DRY_PWV
    if k in ('yield', 'yield_dry'):
        if b in NO_DESIGNED:
            return empty
        sel = (U['fin10'][u] > 0) & (U['ndes'][u] > 0)
        if k == 'yield_dry':
            sel &= dry
        return t[sel], U['fin10'][u][sel] / U['ndes'][u][sel]
    if k == 'anet':
        sel = U['inv'][u] > 0
        return t[sel], 1 / np.sqrt(U['inv'][u][sel])
    if k in ('net', 'net_dry'):
        sel = np.isfinite(U['netmed'][u])
        if k == 'net_dry':
            sel &= dry
        return t[sel], U['netmed'][u][sel]
    return empty


def agg(sc, b, k, a_from, a1, daily=True):
    """(per-obs t, v), (daily t, v), (weekly t, v) for metric k over [a_from, a1); weekly bins start on Sundays.
    As in the SAT reports, days and weeks with no data have no value."""
    empty = (np.array([]), np.array([]))
    if MSRC[k] == 'group':
        if k not in sc.A[b]:
            return empty, empty, empty
        v, w = sc.A[b][k]
        g = sc.G[b]
        i0, i1 = np.searchsorted(g['t'], [a_from, a1])
        t, vv, ww, ui = g['t'][i0:i1], v[i0:i1], w[i0:i1], g['uidx'][i0:i1]
        ok = ww > 0
        t, vv, ww, ui = t[ok], vv[ok], ww[ok], ui[ok]
        if not len(t):
            return empty, empty, empty

        def pooled(keyv):
            kk, inv = np.unique(keyv, return_inverse=True)
            W = np.bincount(inv, ww)
            V = np.bincount(inv, ww * vv)
            m = W > 0
            return kk[m].astype(float), np.array([out_value(k, x) for x in V[m] / W[m]])
        uk, uv = pooled(ui)
        return (sc.ot[uk.astype(int)], uv), (pooled(_day(t)) if daily else empty), pooled(sunday(t))
    T = sc.ot if MSRC[k] == 'obs' else sc.G[b]['t']
    pts = unit_points(sc, b, k, a_from, a1)
    dd = (np.arange(np.floor(a_from / DAY) * DAY, a1, DAY)) if daily else np.zeros(0)
    if len(dd):
        dd = dd[(np.searchsorted(T, dd + DAY) - np.searchsorted(T, dd)) > 0]
    dv = np.array([sc.wval(b, k, d, d + DAY)[0] for d in dd])
    ww_ = np.arange(float(sunday(a_from)), a1, WEEK)
    ww_ = ww_[(np.searchsorted(T, np.minimum(ww_ + WEEK, a1)) - np.searchsorted(T, np.maximum(ww_, a_from))) > 0]
    wv = np.array([sc.wval(b, k, max(w, a_from), min(w + WEEK, a1))[0] for w in ww_])
    md = np.isfinite(dv)
    mw = np.isfinite(wv)
    return pts, (dd[md] + DAY / 2, dv[md]), (ww_[mw], wv[mw])


def ytitle(k):
    lab = re.sub('<[^>]+>', '', MLAB[k]).replace('&lt;', '<').replace('&gt;', '>')
    u = MUNIT.get(k)
    if u in ('frac%', '%') and '%' not in lab:
        return f'{lab} [%]'
    if u == 'k':
        return f'{lab} [det-h]'
    return lab


def robust_range(core, extra):
    """y-range from the bulk of the data (sat_quality_reports.robust_range); anything outside is drawn at the edge."""
    core = np.asarray([v for v in core if v is not None and np.isfinite(v)], float)
    extra = np.asarray([v for v in extra if v is not None and np.isfinite(v)], float)
    if len(core) >= 10:
        q02, q25, q50, q75, q98 = np.quantile(core, [0.02, 0.25, 0.5, 0.75, 0.98])
        iqr = q75 - q25
        lo, hi = (max(q02, q50 - 5 * iqr), min(q98, q50 + 5 * iqr)) if iqr > 0 else (q02, q98)
    elif len(core):
        lo, hi = core.min(), core.max()
    elif len(extra):
        lo, hi = extra.min(), extra.max()
    else:
        return None
    span = (hi - lo) or abs(hi) or 1.0
    near = extra[(extra >= lo - 2 * span) & (extra <= hi + 2 * span)]
    if len(near):
        lo, hi = min(lo, near.min()), max(hi, near.max())
    pad = 0.06 * ((hi - lo) or abs(hi) or 1.0)
    return [float(lo - pad), float(hi + pad)]


def clipped_line(x, y, lo, hi, base):
    y = np.asarray(y, float)
    keep = np.isfinite(y) & (y >= lo) & (y <= hi)
    tr = [dict(base, x=list(x), y=[sig(v) if k_ else None for v, k_ in zip(y, keep)])]
    for sel, edge, sym, word in [(np.isfinite(y) & (y > hi), hi, 'triangle-up', 'above'), (np.isfinite(y) & (y < lo), lo, 'triangle-down', 'below')]:
        if sel.any():
            tr.append(dict(type='scatter', mode='markers', x=[xx for xx, s in zip(x, sel) if s], y=[edge] * int(sel.sum()),
                           marker=dict(color=base['line']['color'], size=9, symbol=sym), customdata=[round(float(v), 3) for v in y[sel]],
                           hovertemplate=f'%{{x}}: %{{customdata}} ({word} the axis range)<extra>{base["name"]}</extra>',
                           legendgroup=base.get('legendgroup'), showlegend=False))
    return tr


def band_color(sc, j, b):
    return BAND_COL[b] if sc.combined else TWO[j % 2]


def fig_trend(sc, keys, a0, a1, cad):
    """Focused time series (sat_quality_reports.fig_trend): per-observation points, daily and weekly values over the
    interval and the 8 weeks (weekly report) or 6 months (monthly) before it, against the typical week (shaded:
    25-75% of weekly values since the ASO start, low-data weeks left out; dashed: median). One quantity at a time,
    chosen in the menu. The combined view draws one line per band, without points or typical bands (as the SATs'
    combined view)."""
    keys = [k for k in keys if k in MSRC]
    x0 = a0 - (8 * WEEK if cad == 'weekly' else 182 * DAY)
    multi = sc.combined
    traces, layout_by, spans, kept = [], {}, [], []
    for k in keys:
        scl = scale_of(k)
        first = len(traces)
        shapes = [dict(type='rect', xref='x', yref='paper', x0=ptime([a0])[0], x1=ptime([a1])[0], y0=0, y1=1,
                       fillcolor='rgba(255,215,0,0.22)', line=dict(width=0), layer='below')]
        series, core, extra = [], [], []
        for j, b in enumerate(sc.bands):
            if MSRC[k] == 'obs' and j > 0:
                continue
            c = band_color(sc, j, b) if MSRC[k] != 'obs' else '#42526E'
            nm = b if MSRC[k] != 'obs' else 'all obs'
            (pt, pv), (dt_, dv), (wt, wv) = agg(sc, b, k, x0, a1)
            if not (len(dt_) or len(wt)):
                continue
            (_, _), (_, _), (bt, bv) = agg(sc, b, k, BASE, a0, daily=False)
            if len(bt):
                T = sc.ot if MSRC[k] == 'obs' else sc.G[b]['t']
                cnt = np.searchsorted(T, bt + WEEK) - np.searchsorted(T, bt)
                bv = bv[cnt >= max(3 if MSRC[k] == 'obs' else 20, MIN_DATA_FRAC * np.median(cnt))]
            bv = bv[np.isfinite(bv)] if len(bv) else bv
            pv, dv, wv = (np.asarray(x, float) * scl for x in (pv, dv, wv))
            show_obs = bool(len(pt)) and not multi
            core += list(pv if show_obs else dv)
            extra += list(wv)
            if len(bv) >= 5 and not multi:
                q25, q50, q75 = np.quantile(bv, [0.25, 0.5, 0.75]) * scl
                shapes.append(dict(type='rect', xref='paper', yref='y', x0=0, x1=1, y0=q25, y1=q75,
                                   fillcolor=c, opacity=0.10, line=dict(width=0), layer='below'))
                shapes.append(dict(type='line', xref='paper', yref='y', x0=0, x1=1, y0=q50, y1=q50,
                                   line=dict(color=c, width=1, dash='dash')))
                extra += [q25, q75]
            series.append((nm, c, show_obs, pt, pv, dt_, dv, wt, wv))
        if not series:
            continue
        if k in ('yield', 'map_eff', 'yield_dry'):
            tg = {'map_eff': (14, 16)}.get(k, (0.7, 0.8))
            for val, dash in [(tg[0], 'dot'), (tg[1], 'dashdot')]:
                shapes.append(dict(type='line', xref='paper', yref='y', x0=0, x1=1, y0=val * scl, y1=val * scl,
                                   line=dict(color='#5E6C84', dash=dash, width=1)))
        yr = robust_range(core, extra)
        if yr and MUNIT.get(k) in ('frac%', '%'):
            yr = [max(yr[0], -2.0), min(yr[1], 102.0)]
        lo, hi = yr if yr else (-np.inf, np.inf)
        for nm, c, show_obs, pt, pv, dt_, dv, wt, wv in series:
            if show_obs:
                for t_ in bounded(ptime(pt), pv, lo, hi, f'{nm} per obs', c, '', size=3):
                    t_['marker']['opacity'] = 0.35
                    t_['legendgroup'] = nm
                    traces.append(t_)
            if len(dt_):
                traces += clipped_line(ptime(dt_), dv, lo, hi, dict(
                    type='scatter', mode='lines+markers', name=f'{nm} daily', legendgroup=nm, marker=dict(size=4),
                    line=dict(color=c, width=1), hovertemplate=f'%{{x|%Y-%m-%d}}: %{{y:.3g}}<extra>{nm} daily</extra>'))
            if len(wt):
                traces += clipped_line(ptime(wt + 3.5 * DAY), wv, lo, hi, dict(
                    type='scatter', mode='lines+markers', name=f'{nm} weekly', legendgroup=nm, marker=dict(size=9, symbol='square'),
                    line=dict(color=c, width=3), hovertemplate=f'week of %{{x|%Y-%m-%d}}: %{{y:.3g}}<extra>{nm} weekly</extra>'))
        spans.append((first, len(traces)))
        layout_by[k] = dict(shapes=shapes, yr=yr)
        kept.append(k)
    if not traces:
        return None
    buttons = []
    for i, k in enumerate(kept):
        a, b_ = spans[i]
        args2 = {'shapes': layout_by[k]['shapes'], 'yaxis.title.text': ytitle(k)}
        if layout_by[k]['yr']:
            args2['yaxis.range'] = layout_by[k]['yr']
            args2['yaxis.autorange'] = False
        else:
            args2['yaxis.autorange'] = True
        buttons.append(dict(label=re.sub('<[^>]+>', '', MLAB[k]).replace('&lt;', '<').replace('&gt;', '>'), method='update',
                            args=[{'visible': [a <= q < b_ for q in range(len(traces))]}, args2]))
    for q, t_ in enumerate(traces):
        t_['visible'] = spans[0][0] <= q < spans[0][1]
    k0 = kept[0]
    lay = dict(height=440, margin=dict(l=70, r=20, t=70, b=40), plot_bgcolor='white', shapes=layout_by[k0]['shapes'],
               xaxis=dict(gridcolor='#eee', range=[ptime([x0])[0], ptime([a1 + DAY])[0]], type='date'),
               yaxis=dict(gridcolor='#eee', title=ytitle(k0)),
               updatemenus=[dict(buttons=buttons, direction='down', x=0, xanchor='left', y=1.2, yanchor='top')],
               legend=dict(orientation='h', x=1, xanchor='right', y=1.2, font=dict(size=10)))
    if layout_by[k0]['yr']:
        lay['yaxis']['range'] = layout_by[k0]['yr']
    return dict(data=traces, layout=lay)


def fig_pwv(sc, a0, a1):
    i0, i1 = np.searchsorted(APEX_T, [a0, a1])
    t, p = APEX_T[i0:i1], APEX_P[i0:i1]
    if len(t) > 6000:
        k = len(t) // 6000 + 1
        t, p = t[::k], p[::k]
    tr = bounded(ptime(t), p, 0, PWV_MAX, 'APEX PWV', '#17becf', 'mm', mode='markers', size=3)
    j0, j1 = np.searchsorted(sc.ot, [a0, a1])
    shapes = [dict(type='rect', xref='x', yref='paper', x0=ptime([s])[0], x1=ptime([s + d])[0], y0=0, y1=0.06,
                   fillcolor='rgba(46,125,50,0.6)', line=dict(width=0)) for s, d in zip(sc.ot[j0:j1], sc.odur[j0:j1])]
    frac = (p > PWV_MAX).mean() if len(p) else 0
    shapes.append(dict(type='line', xref='paper', yref='y', x0=0, x1=1, y0=DRY_PWV, y1=DRY_PWV, line=dict(color='#42526E', dash='dash', width=1)))
    tr[0]['name'] = 'APEX PWV'
    tr.append(dict(type='scatter', mode='markers', x=[None], y=[None], name='CMB observation running (strip along the bottom)',
                   marker=dict(symbol='square', size=10, color='rgba(46,125,50,0.6)')))
    tr.append(dict(type='scatter', mode='lines', x=[None], y=[None], name=f'{DRY_PWV:g} mm cut', line=dict(color='#42526E', dash='dash', width=1)))
    tr.append(dict(type='scatter', mode='markers', x=[None], y=[None], name=f'above {PWV_MAX:g} mm ({100 * frac:.0f}% of samples)',
                   marker=dict(symbol='triangle-up', size=8, color='#17becf')))
    return dict(data=tr, layout=dict(height=320, margin=dict(l=60, r=20, t=40, b=40), plot_bgcolor='white', shapes=shapes,
                                     xaxis=dict(range=[iso(a0, '%Y-%m-%d %H:%M'), iso(a1, '%Y-%m-%d %H:%M')], type='date', gridcolor='#eee'),
                                     yaxis=dict(title='APEX PWV [mm]', range=[0, PWV_MAX * 1.04], gridcolor='#eee'),
                                     legend=dict(orientation='h', y=1.15, font=dict(size=10))))


def fig_obs_vs_pwv(sc, a0, a1, key, unit, ylo=None, yhi=None):
    """Per-observation quantity vs PWV: the ASO history as median and 25-75% band per PWV bin, this interval as points."""
    traces, shapes, core, extra = [], [], [], []
    scl = 100.0 if key == 'yield' else 1.0
    data = []
    for j, b in enumerate(sc.bands):
        t, v = unit_points(sc, b, key, BASE, a1)
        if not len(t):
            continue
        pw = sc.opwv[np.searchsorted(sc.ot, t)]          # t are observation start times from sc.ot
        v = np.asarray(v, float) * scl
        h = (t < a0) & np.isfinite(pw) & np.isfinite(v)
        r = (t >= a0) & (t < a1) & np.isfinite(pw) & np.isfinite(v)
        data.append((j, b, pw, v, h, r))
        core += list(v[h])
    if not data:
        return None
    if key == 'yield':
        for val, dash in [(70, 'dot'), (80, 'dashdot')]:
            shapes.append(dict(type='line', xref='paper', yref='y', x0=0, x1=1, y0=val, y1=val, line=dict(color='#5E6C84', dash=dash, width=1)))
            extra.append(val)
    yr = [ylo, yhi] if ylo is not None and yhi is not None else robust_range(core, extra)
    if yr is None:
        return None
    lo, hi = yr
    mids = [(a + b_) / 2 for a, b_ in zip(PLOT_BINS[:-1], PLOT_BINS[1:])] + [PWV_MAX + 0.15]
    for j, b, pw, v, h, r in data:
        c = band_color(sc, j, b)
        rgb = ','.join(str(int(c[i:i + 2], 16)) for i in (1, 3, 5))
        idx = np.digitize(np.minimum(pw, PWV_MAX + 0.1), PLOT_BINS[1:])
        med, q25, q75, xs = [], [], [], []
        for m in range(len(mids)):
            vv = v[h & (idx == m)]
            if len(vv) >= 10:
                a_, b2, c_ = np.quantile(vv, [0.25, 0.5, 0.75])
                xs.append(mids[m]); q25.append(a_); med.append(b2); q75.append(c_)
        if xs:
            traces.append(dict(type='scatter', mode='lines', x=xs + xs[::-1], y=list(np.clip(q75, lo, hi)) + list(np.clip(q25, lo, hi))[::-1],
                               fill='toself', fillcolor=f'rgba({rgb},0.15)', line=dict(width=0), name=f'{b} history 25–75%',
                               legendgroup=b, hoverinfo='skip'))
            traces.append(dict(type='scatter', mode='lines+markers', x=xs, y=[round(float(x), 4) for x in med], name=f'{b} history median',
                               line=dict(color=c, width=2), marker=dict(size=5), legendgroup=b,
                               hovertemplate=f'PWV %{{x:.2f}} mm: median %{{y:.3g}}<extra>{b} history</extra>'))
        xr = np.minimum(pw[r], PWV_MAX + 0.15)
        for t_ in bounded(list(np.round(xr, 3)), v[r], lo, hi, f'{b} this interval', c, unit, size=7):
            t_['marker']['line'] = dict(color='white', width=1)
            t_['legendgroup'] = b
            traces.append(t_)
    shapes.append(dict(type='line', xref='x', yref='paper', x0=DRY_PWV, x1=DRY_PWV, y0=0, y1=1, line=dict(color='#42526E', dash='dash', width=1)))
    return dict(data=traces, layout=dict(
        height=420, margin=dict(l=70, r=20, t=40, b=50), plot_bgcolor='white', shapes=shapes,
        annotations=[dict(x=DRY_PWV, y=1, xref='x', yref='paper', text=f' {DRY_PWV:g} mm cut', showarrow=False, xanchor='left', yanchor='top',
                          font=dict(size=10, color='#42526E'))],
        xaxis=dict(title=f'APEX PWV [mm] (≥ {PWV_MAX:g} drawn at the right edge)', range=[0, PWV_MAX + 0.3], gridcolor='#eee'),
        yaxis=dict(title=unit, gridcolor='#eee', range=yr), legend=dict(orientation='h', y=1.12, font=dict(size=10))))


def fig_hist(sc, a0, a1, key, unit):
    traces = []
    for j, b in enumerate(sc.bands):
        t, v = unit_points(sc, b, key, BASE, a1)
        v = np.asarray(v, float)
        c = band_color(sc, j, b)
        h = v[(t < a0) & np.isfinite(v)]
        r = v[(t >= a0) & (t < a1) & np.isfinite(v)]
        if len(h) < 20:
            continue
        lo, hi = np.quantile(h, [0.005, 0.995])
        bins = dict(start=float(lo), end=float(hi), size=float((hi - lo) / 40) or 1e-6)
        traces.append(dict(type='histogram', x=list(np.clip(h, lo, hi)), histnorm='probability density', xbins=bins, name=f'{b} history',
                           marker=dict(color=c), opacity=0.25))
        if len(r):
            traces.append(dict(type='histogram', x=list(np.clip(r, lo, hi)), histnorm='probability density', xbins=bins, name=f'{b} this interval',
                               marker=dict(color='rgba(0,0,0,0)', line=dict(color=c, width=2))))
    if not traces:
        return None
    return dict(data=traces, layout=dict(barmode='overlay', height=330, margin=dict(l=60, r=20, t=30, b=50), plot_bgcolor='white',
                                         xaxis=dict(title=f'{unit} (values beyond the 0.5–99.5% range piled at the edges)', gridcolor='#eee'),
                                         yaxis=dict(title='density', gridcolor='#eee'), legend=dict(orientation='h', y=1.12)))


def fig_daily(sc, a0, a1):
    cats = collections.OrderedDict([('in archive', '#2ca02c'), ('lost: all dets cut', '#ff7f0e'), ('lost: no metadata', '#d62728'),
                                    ('lost: crash', '#7f7f7f'), ('lost: not attempted', '#bcbd22')])
    cat_of = {'archived': 'in archive', 'no_metadata': 'lost: no metadata', 'crash': 'lost: crash', 'not_attempted': 'lost: not attempted'}
    cnt = collections.defaultdict(collections.Counter)
    for b in sc.bands:
        g = sc.G[b]
        i0, i1 = np.searchsorted(g['t'], [a0, a1])
        for t, l in zip(g['t'][i0:i1], g['loss'][i0:i1]):
            cnt[iso(t)][cat_of.get(str(l), 'lost: all dets cut')] += 1
    if not cnt:
        return None
    days = sorted(cnt)
    tr = [dict(type='bar', x=days, y=[cnt[d][c] for d in days], name=c, marker=dict(color=col),
               hovertemplate=f'%{{x}}: %{{y}} groups<extra>{c}</extra>') for c, col in cats.items() if any(cnt[d][c] for d in days)]
    return dict(data=tr, layout=dict(barmode='stack', height=300, margin=dict(l=60, r=20, t=30, b=40), plot_bgcolor='white',
                                     xaxis=dict(range=[iso(a0), iso(a1)], type='date'), yaxis=dict(title='groups per day (all bands)', gridcolor='#eee'),
                                     legend=dict(orientation='h', y=1.15)))


def fig_presence(sc, a0, a1):
    """Tube view: % of each day's tube-obs that include the wafer slot. Combined: % of each day's scans that include the tube."""
    i0, i1 = np.searchsorted(sc.ot, [a0 - 14 * DAY, a1])
    if i1 <= i0:
        return None
    days = [iso(t) for t in sc.ot[i0:i1]]
    ud = sorted(set(days))
    z, tx = [], []
    for m in sc.members:
        has, n = collections.Counter(), collections.Counter()
        for d, mem in zip(days, sc.omem[i0:i1]):
            n[d] += 1
            has[d] += m in mem
        z.append([round(100 * has[d] / n[d], 1) for d in ud])
        tx.append([f'{m} {d}: in {has[d]} of {n[d]} CMB {"scans" if sc.combined else "tube-obs"}' for d in ud])
    x0 = next((d for d in ud if d >= iso(a0)), ud[0])
    what = 'tube' if sc.combined else 'wafer slot'
    ylab = [m if sc.combined else f'{m} ({sc.ufm_of.get((sc.name, m), "?")})' for m in sc.members]
    return dict(data=[dict(type='heatmap', z=z, x=ud, y=ylab, customdata=tx, hovertemplate='%{customdata}<extra></extra>',
                           colorscale=[[0, '#d62728'], [0.5, '#fdd49e'], [1, '#2ca02c']], zmin=0, zmax=100, xgap=1, ygap=1,
                           colorbar=dict(title=dict(text='% of the day\'s CMB obs', side='right'), thickness=10))],
                layout=dict(height=max(260, 60 + 24 * len(sc.members)), margin=dict(l=110, r=20, t=40, b=50), plot_bgcolor='white',
                            title=dict(text=f'{what.capitalize()} presence: % of each day\'s CMB {"scans" if sc.combined else "tube-obs"} '
                                            f'that include the {what}', font=dict(size=13), x=0.01),
                            xaxis=dict(title='day (UTC)'), yaxis=dict(title=what),
                            shapes=[dict(type='rect', xref='x', yref='paper', x0=x0, x1=ud[-1], y0=-0.02, y1=1.02,
                                         line=dict(color='black', width=2), fillcolor='rgba(0,0,0,0)')]))


def fig_monthly_bars(sc, a0, a1):
    """Monthly detector-hours acquired (light) and retained (solid), and retention in its own panel below."""
    tr = []
    for j, b in enumerate(sc.bands):
        g = sc.G[b]
        sel = g['t'] < a1
        if not sel.any():
            continue
        mon = [iso(t, '%Y-%m') for t in g['t'][sel]]
        df = pd.DataFrame(dict(m=mon, acq=g['acq_s'][sel] / 3600, ret=g['ret_s'][sel] / 3600)).groupby('m').sum()
        c = band_color(sc, j, b)
        rgb = ','.join(str(int(c[i:i + 2], 16)) for i in (1, 3, 5))
        tr.append(dict(type='bar', x=list(df.index), y=[round(v / 1e3, 1) for v in df['acq']], name=f'{b} acquired',
                       marker=dict(color=f'rgba({rgb},0.30)', line=dict(color=c, width=1)), offsetgroup=f'{b}a',
                       hovertemplate=f'%{{x}}: %{{y}}k det-h acquired<extra>{b}</extra>'))
        tr.append(dict(type='bar', x=list(df.index), y=[round(v / 1e3, 1) for v in df['ret']], name=f'{b} retained',
                       marker=dict(color=c), offsetgroup=f'{b}r', hovertemplate=f'%{{x}}: %{{y}}k det-h retained<extra>{b}</extra>'))
        rt = df['ret'] / df['acq'].where(df['acq'] > 0)
        tr.append(dict(type='scatter', mode='lines+markers', x=list(rt.index), y=[None if not np.isfinite(v) else round(100 * v, 1) for v in rt],
                       name=f'{b} retention', yaxis='y2', line=dict(color=c, width=2), marker=dict(size=6),
                       hovertemplate=f'%{{x}}: %{{y}}% of acquired det-h retained<extra>{b}</extra>'))
    if not tr:
        return None
    m0, m1 = iso(a0, '%Y-%m'), iso(a1 - 1, '%Y-%m')
    return dict(data=tr, layout=dict(
        barmode='group', height=480, margin=dict(l=70, r=20, t=30, b=40), plot_bgcolor='white', xaxis=dict(anchor='y2'),
        yaxis=dict(title='detector-hours [thousand]', gridcolor='#eee', domain=[0.40, 1.0]),
        yaxis2=dict(title='retention [%]', gridcolor='#eee', domain=[0.0, 0.30], range=[0, 100], anchor='x'),
        shapes=[dict(type='rect', xref='x', yref='paper', x0=m0, x1=m1, y0=0, y1=1, fillcolor='rgba(255,215,0,0.25)',
                     line=dict(width=0), layer='below')],
        legend=dict(orientation='h', y=1.12)))


# ------------------------------------------------------------------ headline

FOLD_NOTE = {}


def headline(ev, wafer_notes_, pwv, oc):
    """Short summary (sat_quality_reports.headline): conditions, at most five things that need a look, at most three
    UFM notes, counts; everything else in a collapsed details block."""
    def name(k):
        sec = next(x[2] for x in M if x[0] == k)
        bare = re.sub('<[^>]+>', '', MLAB[k])
        return {'2.1a': f'Groups lost at {bare}', '2.2a': f'Detectors cut at {bare}', '2.3': f'Samples flagged by {bare}'}.get(sec, bare)

    def sev(x):
        za = x.get('z_adj')
        if za is not None and np.isfinite(za):
            return abs(za)
        iqr = (x.get('p75', 0) - x.get('p25', 0)) or 1e-9
        return abs(x['value'] - x['med']) / iqr

    FOLD_NOTE.clear()
    cond = []
    if pwv and 'med' in pwv:
        cond.append(f'PWV {fmt("pwv", pwv["value"])} mm (typical {fmt("pwv", pwv["p25"])}–{fmt("pwv", pwv["p75"])})')
    if oc and 'med' in oc:
        cond.append(f'{fmt("obs_count", oc["value"])} CMB observations / week (typical {fmt("obs_count", oc["med"])})')
    L = ['<b>Conditions:</b> ' + '; '.join(cond) + '.'] if cond else []
    groups = {'worse': {}, 'weather': {}, 'better': {}, 'watch': {}}
    counts = {'normal': 0, 'worse': 0, 'weather': 0, 'better': 0, 'watch': 0}
    seen_obs = set()
    for col, e in ev.items():
        for k, x in e.items():
            if MDIR.get(k, 0) == 0 or not isinstance(x, dict) or x.get('status') not in counts:
                continue
            ccol = col
            if MSRC.get(k) == 'obs':                       # the same for every band: count once
                if k in seen_obs:
                    continue
                seen_obs.add(k)
                ccol = 'all bands'
            counts[x['status']] += 1
            if x['status'] in groups:
                groups[x['status']].setdefault(k, []).append((ccol, x))
    if 'obs_count' in groups['worse'] or 'obs_hours' in groups['worse']:
        lead = 'obs_count' if 'obs_count' in groups['worse'] else 'obs_hours'
        folded = [k for k in OBS_TIME_FAMILY if k in groups['worse'] and k != lead]
        for k in folded:
            groups['worse'].pop(k)
        if folded:
            FOLD_NOTE[lead] = ' <small>(and what follows from it: ' + ', '.join(re.sub('<[^>]+>', '', MLAB[k]) for k in folded) + ')</small>'

    def line(k, items):
        parts = []
        for col, x in items:
            ex = f'expected {fmt(k, x["expected"])}, ' if np.isfinite(x.get('expected', np.nan)) else ''
            parts.append(f'{col} {fmt(k, x["value"])} <small>({ex}typical {fmt(k, x.get("med"))})</small>')
        return f'{name(k)}: ' + '; '.join(parts) + FOLD_NOTE.get(k, '')
    worse = sorted(groups['worse'], key=lambda k: -max(sev(x) for _, x in groups['worse'][k]))
    if worse:
        L.append('<b>Needs a look</b> (worse than usual, not explained by PWV):<ul>'
                 + ''.join(f'<li>{line(k, groups["worse"][k])}</li>' for k in worse[:5]) + '</ul>')
    else:
        L.append('<b>Nothing needs a look:</b> every quantity is within its usual range or explained by the PWV.')
    if wafer_notes_:
        L.append('<b>UFMs:</b> ' + ' '.join(wafer_notes_[:3]) + (f' <small>(+{len(wafer_notes_) - 3} more below)</small>' if len(wafer_notes_) > 3 else ''))
    L.append(f'<small>{counts["normal"]} normal · {counts["weather"]} worse but expected for this PWV · {counts["better"]} better · '
             f'{counts["watch"]} on too few groups to judge · {counts["worse"]} worse</small>')
    det = []
    if len(worse) > 5:
        det.append('<b>More worse than usual:</b><ul>' + ''.join(f'<li>{line(k, groups["worse"][k])}</li>' for k in worse[5:]) + '</ul>')
    for st, title in (('weather', 'Worse, but as expected for this PWV'), ('watch', 'Outside the usual range on too few groups'),
                      ('better', 'Better than usual')):
        if groups[st]:
            det.append(f'<b>{title}:</b><ul>' + ''.join(f'<li>{line(k, v)}</li>' for k, v in groups[st].items()) + '</ul>')
    if len(wafer_notes_) > 3:
        det.append('<b>More UFM notes:</b><ul>' + ''.join(f'<li>{w}</li>' for w in wafer_notes_[3:]) + '</ul>')
    if det:
        L.append('<details><summary>Details</summary>' + ''.join(det) + '</details>')
    return L


def wafer_notes(sc, a0, a1):
    """Wafer slots (tube view) or tubes (combined) in fewer observations than usual, and UFMs whose archive share,
    main cuts, flags or white noise are well off both their own history and the other UFMs
    (sat_quality_reports.wafer_notes)."""
    out = []
    L = a1 - a0
    starts = np.arange(BASE, a0 - L + 1, WEEK)
    for m in sc.members:
        pres = np.array([m in s for s in sc.omem], float)

        def val(s0, s1):
            i0, i1 = np.searchsorted(sc.ot, [s0, s1])
            return pres[i0:i1].mean() if i1 > i0 else np.nan
        r = val(a0, a1)
        h = np.array([val(s0, s0 + L) for s0 in starts])
        h = h[np.isfinite(h)]
        if len(h) >= 5 and np.isfinite(r) and r < min(0.95, np.quantile(h, 0.05)):
            lab = f'tube {m}' if sc.combined else f'{m} ({sc.ufm_of.get((sc.name, m), "?")})'
            out.append(f'{lab} in {100 * r:.0f}% of CMB observations (usually {100 * np.median(h):.0f}%).')
    note_keys = (['archive_frac'] + [f'cut_{i}' for i, lab in CUT_STEPS if lab in ('detcal_nan_cuts', 'det_bias_flags')]
                 + ['flag_total', 'wn_T'])
    for b in sc.bands:
        g = sc.G[b]
        for wf in sorted(set(g['wafer'].tolist())):
            gi = np.where(g['wafer'] == wf)[0]
            tw = g['t'][gi]
            ri = (tw >= a0) & (tw < a1)
            if ri.sum() < 30:
                continue
            notes = []
            for k in note_keys:
                if k not in sc.A[b]:
                    continue
                v, wt = sc.A[b][k]
                v, wt = v[gi], wt[gi]
                hw = (tw >= BASE) & (tw < a0) & (wt > 0)
                if hw.sum() < 200 or wt[ri].sum() <= 0:
                    continue
                rv = out_value(k, (v[ri] * wt[ri]).sum() / wt[ri].sum())
                hv = out_value(k, (v[hw] * wt[hw]).sum() / wt[hw].sum())
                band_r = sc.gval(b, k, a0, a1)[0]
                d = MDIR[k]
                if not np.isfinite(rv):
                    continue
                if k in LOG_METRICS:
                    big = d * (rv / hv - 1) >= 0.25 and d * (rv / band_r - 1) >= 0.15
                else:
                    big = d * (rv - hv) >= 0.05 and d * (rv - band_r) >= 0.03
                if big:
                    notes.append(f'{re.sub("<[^>]+>", "", MLAB[k])} {fmt(k, rv)} (its usual {fmt(k, hv)}; other UFMs {fmt(k, band_r)})')
            if notes:
                tube, ws = (wf.split() if sc.combined else (sc.name, wf))
                out.append(f'{b} {wf} ({sc.ufm_of.get((tube, ws), "?")}): ' + '; '.join(notes) + '.')
    return out


# ------------------------------------------------------------------ html

CSS = """
:root{--ink:#172B4D;--muted:#5E6C84;--line:#DFE1E6;--soft:#F4F5F7}
body{font-family:-apple-system,"Segoe UI",Roboto,Arial,sans-serif;color:var(--ink);background:#fff;margin:0;line-height:1.5}
header{background:var(--soft);border-bottom:3px solid var(--accent);padding:12px 24px;display:flex;flex-wrap:wrap;gap:10px;align-items:baseline;justify-content:space-between}
header h1{margin:0;font-size:21px}header nav a{margin-left:14px;color:var(--ink);font-size:14px}
main{max-width:1200px;margin:0 auto;padding:6px 24px 48px}
h2{font-size:19px;border-bottom:1px solid var(--line);padding-bottom:4px;margin-top:34px}h3{font-size:16px;margin:22px 0 6px}
table{border-collapse:collapse;font-size:13.5px;margin:8px 0}td,th{border-bottom:1px solid var(--line);padding:4px 9px;text-align:left;vertical-align:middle}
th{background:var(--soft);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.st{display:inline-block;font-size:11px;padding:0 7px;border-radius:9px;color:#fff}
.st-pass{background:#fff;color:#1a7f37;box-shadow:inset 0 0 0 1px #1a7f37}.st-fail{background:#fff;color:#b2182b;box-shadow:inset 0 0 0 1px #b2182b}
.st-normal{background:#1a7f37}.st-better{background:#1a7f37}.st-weather{background:#2166ac}.st-worse{background:#b2182b}.st-watch{background:#b35806}
.st-info{background:#5E6C84}
.head{border:1px solid var(--line);border-left:5px solid var(--accent);border-radius:6px;padding:8px 16px;margin:14px 0}
.head p{margin:6px 0}.head ul{margin:2px 0 6px 18px;padding:0}.note{color:var(--muted);font-size:12.5px}
.legend svg{vertical-align:middle}code{background:var(--soft);padding:0 4px;border-radius:3px}
.kv td:first-child{color:var(--muted)}small{color:var(--muted)}
.wrap{overflow-x:auto}
"""

LEGEND = ('<p class="note legend">Range bar: <svg width="160" height="16"><line x1="20" y1="8" x2="112" y2="8" stroke="#8993A4" stroke-width="1.5"/>'
          '<rect x="40" y="4" width="50" height="8" rx="2" fill="#C1C7D0"/><line x1="62" y1="2" x2="62" y2="14" stroke="#42526E" stroke-width="2"/>'
          '<path d="M105 3 L110 8 L105 13 L100 8 Z" fill="none" stroke="#b2182b" stroke-width="1.5"/><circle cx="135" cy="8" r="4.5" fill="#b2182b"/></svg> '
          'box: typical (middle half, 25–75%) of earlier windows of the same length with a normal amount of data; whiskers: 10–90%; '
          'tick: median; ◇: expected at this interval\'s PWV; ●: this interval. Status: <span class="st st-worse">worse</span> at least 3 robust '
          'standard deviations (IQR / 1.35) on the bad side of the median and not explained by PWV; <span class="st st-weather">weather</span> '
          'as far out but as expected for this PWV; <span class="st st-better">better</span> as far out on the good side; '
          '<span class="st st-normal">normal</span> otherwise; <span class="st st-watch">watch</span> a departure on fewer than '
          f'{MIN_GROUPS_ANOM} groups.</p>')

REPORT = Template(r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title><script src="{{ plotly_js }}"></script><style>{{ css }} :root{--accent:{{ color }}}</style></head><body>
<header><h1>{{ title }}</h1><nav>{% if prev %}<a href="../{{ prev }}/report.html">← {{ prev }}</a>{% endif %}<a href="../../index.html">{{ scope }} reports</a><a href="../../../index.html">all</a>{% if next %}<a href="../{{ next }}/report.html">{{ next }} →</a>{% endif %}</nav></header>
<main>
<div class="head">{% for h in head %}<p>{{ h|safe }}</p>{% endfor %}</div>
<p class="note">{{ window_note|safe }}</p>
{{ legend|safe }}
{% if grid %}<h2>Tubes</h2><p class="note">Worst status among each tube's quantities in this interval (in the order
<span class="st st-worse">worse</span>, <span class="st st-watch">watch</span>, <span class="st st-weather">weather</span>,
<span class="st st-better">better</span>, <span class="st st-normal">normal</span>), with its per-detector NET-equivalent [aW√s] and
archive share. Click a tube for its report.</p>
<div class="wrap"><table><tr><th>Tube</th>{% for b in grid_bands %}<th style="text-align:center">{{ b }}</th>{% endfor %}</tr>
{% for t, row in grid %}<tr><td><a href="../../../{{ t }}/{{ cad }}/{{ label }}/report.html">{{ t }}</a></td>{% for b in grid_bands %}<td class="num" style="text-align:center">{% if row[b] %}<span class="st st-{{ row[b][0] }}">{{ row[b][0] }}</span><br><small>{{ row[b][1] }} · {{ row[b][2] }}</small>{% endif %}</td>{% endfor %}</tr>{% endfor %}
</table></div>{% endif %}
{% for sec in sections %}<h2>{{ sec.id }} {{ sec.title }}</h2>
{% if compact %}<div class="wrap"><table><tr><th>Quantity</th>{% for c in cols %}<th style="text-align:center">{{ c }}</th>{% endfor %}</tr>
{% for r in sec.rows %}<tr><td>{{ r.label|safe }}</td>{% for x in r.cells %}<td class="num" title="usual {{ x.usual|striptags }}{% if x.exp %}; expected at this PWV {{ x.exp }}{% endif %}">{{ x.value }}<br>{{ x.tag|safe }}</td>{% endfor %}</tr>{% endfor %}
</table></div><p class="note">Hover a value for its usual range and the value expected at this PWV; the tube reports have the range bars.</p>
{% else %}<div class="wrap"><table><tr><th>Quantity</th>{% for c in cols %}<th colspan="4" style="text-align:center">{{ c }}</th>{% endfor %}</tr>
<tr><th></th>{% for c in cols %}<th>This interval</th><th>Usual</th><th>At this PWV</th><th></th>{% endfor %}</tr>
{% for r in sec.rows %}<tr><td>{{ r.label|safe }}</td>{% for x in r.cells %}<td class="num">{{ x.value }}</td><td class="num">{{ x.usual|safe }}</td><td class="num">{{ x.exp }}</td><td>{{ x.bar|safe }} {{ x.tag|safe }}</td>{% endfor %}</tr>{% endfor %}
</table></div>{% endif %}
{% if sec.note %}<p class="note">{{ sec.note|safe }}</p>{% endif %}
{% for f in sec.figs %}<div id="{{ f.id }}"></div><p class="note">{{ f.note|safe }}</p>{% endfor %}
{% endfor %}
<h2>Files</h2><p class="note"><a href="data.json">data.json</a>: every number on this page. Generated {{ generated }} by <code>lat_quality_reports.py</code>
(so_data_exploration, nersc/lat_full_v1) from the LAT full/v1 preprocessing archive (lat_20261130 stats DB and errlog.txt), the loaded-detector
sweep, the LAT obsdb and the APEX PWV archive. Noise is in relcal-pW (aW√s): the context has no abscal, so there is no K_CMB NET, map depth or NET target.</p>
</main><script>
const FIGS = {{ figs|safe }}; const CFG = {responsive: true, displaylogo: false};
for (const f of Object.values(FIGS)) for (const t of (f ? f.data : [])) if (t.x && t.x.t0 !== undefined) {
  const t0 = t.x.t0; t.x = t.x.d.map(m => new Date((t0 + m) * 60000).toISOString().slice(0, 16).replace('T', ' ')); }
for (const [id, f] of Object.entries(FIGS)) { const el = document.getElementById(id); if (!el) continue;
  if (f && f.data.some(t => (t.x && t.x.length) || (t.z && t.z.length))) Plotly.newPlot(id, f.data, f.layout, CFG);
  else { el.innerHTML = '<p class="note">(no data for this plot)</p>'; } }
</script></body></html>""")

INDEX = Template(r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title><style>{{ css }} :root{--accent:{{ color }}} td a{white-space:nowrap}</style></head><body>
<header><h1>{{ title }}</h1><nav>{% if up %}<a href="../index.html">all</a>{% endif %}</nav></header><main>
{% if intro %}<p>{{ intro|safe }}</p>{% endif %}
{% for blk in blocks %}<h2>{{ blk.title|safe }}</h2>{% if blk.text %}<p>{{ blk.text|safe }}</p>{% endif %}
{% if blk.rows %}<div class="wrap"><table><tr><th>Interval</th><th>Groups</th><th>Reach archive</th><th>Median PWV</th><th>Worse</th><th>Weather</th><th>UFM notes</th></tr>
{% for r in blk.rows %}<tr><td><a href="{{ r.href }}">{{ r.interval }}</a>{% if r.partial %} <small>(partial)</small>{% endif %}</td><td class="num">{{ r.n_groups }}</td><td class="num">{{ r.archive }}</td><td class="num">{{ r.pwv }}</td>
<td class="num">{% if r.n_worse %}<span class="st st-worse">{{ r.n_worse }}</span>{% else %}0{% endif %}</td><td class="num">{{ r.n_weather }}</td><td class="num">{{ r.n_wafer }}</td></tr>{% endfor %}</table></div>{% endif %}
{% endfor %}</main></body></html>""")

TREND = ('Gold: this interval, shown with the {ctx} before it. {pts}Thin line: daily; squares: weekly. {typ}'
         'Dotted / dash-dot: baseline / goal for yield (70% / 80%) and mapping efficiency (14% / 16%). Choose the quantity in the menu.')


def section_rows(cols, evs, sid):
    rows = []
    for k, lab, sec, *_ in M:
        if sec != sid:
            continue
        cells = [cell(k, ev.get(k, {})) for ev in evs]
        if all(c['value'] == '–' for c in cells):
            continue
        rows.append(dict(label=lab, cells=cells))
    if sid == '2.2a':      # sort cut steps by this interval's largest value
        rows.sort(key=lambda r: -max((float(c['value'].rstrip('%')) if c['value'] not in ('–',) else 0) for c in r['cells']))
    return rows


def render(sc, cad, a0, a1, labels, k, root, generated, grid=None):
    a1e = min(a1, DATA_END)
    partial = a1 > DATA_END
    ev = sc.evaluate(a0, a1e)
    cols = list(sc.bands)
    evs = [ev[b] for b in cols]
    pwv_e = evs[0].get('pwv', {})
    oc = evs[0].get('obs_count', {})
    wn = wafer_notes(sc, a0, a1e)
    head = headline({c: e for c, e in zip(cols, evs)}, wn, pwv_e, oc)
    figs, sections = {}, []
    ctx = '8 weeks' if cad == 'weekly' else '6 months'
    trend_note = TREND.format(ctx=ctx, pts='' if sc.combined else 'Small points: each tube-obs. ',
                              typ='' if sc.combined else 'Shaded band and dashed line: the typical week (25–75% and median of weekly '
                                                         'values since the ASO start, low-data weeks left out). ')
    obs_word = 'scan' if sc.combined else 'tube-obs'
    for sid, title in SECTIONS:
        if sid == '2.2' and any(b in NO_DESIGNED for b in cols):
            title = 'Detector-level cuts (fraction of 860 per UFM; LF: of its starting detectors)'
        sec = dict(id=sid, title=title, rows=section_rows(cols, evs, sid), figs=[])
        if sid == '1.1':
            sec['note'] = (f'An observation here is a {obs_word}' + (' (tube-obs starting within 5 min of each other; its time is the '
                           'union of its tube-obs)' if sc.combined else '') + '.')
            figs['f_presence'] = fig_presence(sc, a0, a1e)
            sec['figs'].append(dict(id='f_presence', note=('Which tubes were in each day\'s scans' if sc.combined else
                                                            'Which wafer slots were in each day\'s tube-obs (UFM in brackets)')
                                    + ' (black box: this interval; the two weeks before it for context). Red: missing from the data, '
                                      'not a weather effect.'))
        if sid == '1.2':
            sec['note'] = ('Yield: per observation, the final detectors of groups with &gt; 10 of them ÷ the designed count of the month '
                           '(860 × UFMs), averaged over observations. Mapping efficiency: flag-free detector-seconds of those groups ÷ '
                           '(designed × calendar seconds). Per-detector NET-equivalent: median over groups with &gt; 10 detectors of the '
                           'group-median white noise ÷ √2. Array NET-equivalent: per observation 1/√(Σ N_final / NET_eq²) without '
                           'near-zero-noise groups, median over observations. Flagged = flagged ÷ total_samples. LF has no designed '
                           'count, so no yield or mapping efficiency.')
            figs['f_top'] = fig_trend(sc, ['yield', 'map_eff', 'net', 'anet', 'flag_total', 'obs_count', 'obs_hours', 'pwv'], a0, a1e, cad)
            sec['figs'].append(dict(id='f_top', note=trend_note))
        if sid == '2.1':
            figs['f_attr'] = fig_trend(sc, ['archive_frac', 'obs_all_lost', 'lost_glitches', 'lost_calibrate', 'lost_trends',
                                            'lost_det_bias_flags', 'lost_detcal_nan_cuts', 'lost_no_metadata'], a0, a1e, cad)
            sec['figs'].append(dict(id='f_attr', note=trend_note))
            figs['f_daily'] = fig_daily(sc, a0, a1e)
            sec['figs'].append(dict(id='f_daily', note='Groups per day in this interval (all bands), by outcome.'))
        if sid == '2.1a':
            sec['note'] = ('From the last errlog.txt entry of each lost group. The archive is single-layer, so there is no init → proc '
                           'stage; "relcal missing_factor" is the calibrate step that applies relcal.')
        if sid == '2.2':
            figs['f_cuts'] = fig_trend(sc, ['start_frac', 'yield_g'] + [f'cut_{i}' for i, _ in CUT_STEPS[:8]], a0, a1e, cad)
            sec['figs'].append(dict(id='f_cuts', note=trend_note))
        if sid == '2.3':
            sec['note'] = 'Fraction of total_samples (final detectors × samples); each flag counted excluding the flags before it.'
            figs['f_flags'] = fig_trend(sc, ['flag_total'] + [f'flag_{f}' for f, _ in FLAG_KEYS[:4]], a0, a1e, cad)
            sec['figs'].append(dict(id='f_flags', note=trend_note))
        if sid == '2.4':
            sec['note'] = (f'Observing efficiency per {obs_word}, as the SAT page\'s three curves: all CMB {obs_word}s with final detectors; '
                           '+ APEX PWV &lt; 2 mm (unknown counts as dry) and &gt; 10 final detectors in the band; + excluding flagged samples. '
                           'Preprocessing efficiency: flag-free detector-seconds of groups with &gt; 10 detectors ÷ (detectors get_meta loads × '
                           'duration). Retention: flag-free detector-hours ÷ (starting detectors × duration), archived groups.')
            figs['f_eff'] = fig_trend(sc, ['obs_eff_curve1', 'obs_eff_curve2', 'obs_eff_curve3', 'preproc_eff', 'loading_obs', 'retention'],
                                      a0, a1e, cad)
            sec['figs'].append(dict(id='f_eff', note=trend_note))
            figs['f_month'] = fig_monthly_bars(sc, a0, a1e)
            sec['figs'].append(dict(id='f_month', note='Monthly detector-hours acquired (starting detectors × duration, archived groups) and '
                                                       'retained (flag-free), and retention (line), as on the data-summary page.'))
        if sid == '3':
            sec['note'] = ('Pass criteria: the two dry-observation rows use only this interval\'s observations with APEX PWV &lt; 2 mm (the '
                           'SAT wiki\'s cut), so the weather is held fixed. The status compares them with the same quantity in earlier '
                           'windows; the outlined pill compares the dry yield with the 70% baseline / 80% goal. There is no NET target: '
                           'noise is in relcal-pW.')
            for key, unit, ylo, yhi in [('net', 'NET-equivalent per obs [aW√s]', None, None), ('yield', 'yield per obs [%]', 0, 100)]:
                fid = f'f_pwv_{key}'
                f = fig_obs_vs_pwv(sc, a0, a1e, key, unit, ylo, yhi)
                if f:
                    figs[fid] = f
                    sec['figs'].append(dict(id=fid, note=f'{unit} against APEX PWV (NET-equivalent: the {obs_word}\'s median over its groups; '
                                                         'yield as in 1.2). Line and shaded band: median and middle half (25–75%) of every '
                                                         'ASO observation before this interval in each PWV bin; points: this interval. A point '
                                                         'outside the band at its PWV is unusual for the weather. Dotted / dash-dot: yield '
                                                         'baseline / goal; dashed vertical: the 2 mm cut; ▲/▼: outside the plotted range.'))
            f = fig_hist(sc, a0, a1e, 'net', 'NET-equivalent per obs [aW√s]')
            if f:
                figs['f_hist_net'] = f
                sec['figs'].append(dict(id='f_hist_net', note='Distribution of per-observation NET-equivalent: ASO history (filled) and '
                                                              'this interval (outline).'))
        if sid == '5':
            figs['f_pwv'] = fig_pwv(sc, a0, a1e)
            sec['figs'].append(dict(id='f_pwv', note='APEX PWV through the whole interval, including when not observing. The green strip '
                                                     'along the bottom marks when CMB observations were running.'))
        sections.append(sec)
    for sec in sections:
        sec['figs'] = [f for f in sec['figs'] if figs.get(f['id'])]
    figs = {k_: v for k_, v in figs.items() if v}
    n_worse = sum(1 for e in evs for x in e.values() if isinstance(x, dict) and x.get('status') == 'worse')
    n_weather = sum(1 for e in evs for x in e.values() if isinstance(x, dict) and x.get('status') == 'weather')
    L = a1e - a0
    window_note = (f'{cad.capitalize()} interval {iso(a0, "%Y-%m-%d %H:%M")} to {iso(a1, "%Y-%m-%d %H:%M")} UTC'
                   + (f' (<b>partial: the archive ends {iso(DATA_END, "%Y-%m-%d %H:%M")} UTC</b>)' if partial else '')
                   + f'. "Usual" = every earlier {L / DAY:.3g}-day window with a normal amount of data, stepped by a week, since the ASO '
                   f'start ({iso(BASE, "%Y-%m-%d %H:%M")} UTC; 2025 had another tube set, designed count and relcal segment). '
                   f'Time plots show the interval and the {ctx} before it. Noise in relcal-pW (aW√s; no abscal).')
    d = f'{root}/{sc.name}/{cad}/{labels[k]}'
    os.makedirs(d, exist_ok=True)
    title = f'LAT {sc.name} · {cad} data-quality report · {iso(a0)} to {iso(a1 - 1)}'
    gb = [b for b in C.BANDS if any(b in row for row in grid.values())] if grid else []
    page = REPORT.render(title=title, plotly_js=PLOTLY_JS, css=CSS, color=sc.color,
                         prev=labels[k - 1] if k > 0 else None, next=labels[k + 1] if k + 1 < len(labels) else None,
                         scope=f'LAT {sc.name}', head=head, window_note=window_note, legend=LEGEND, sections=sections, cols=cols,
                         generated=generated, compact=sc.combined, figs=json.dumps(clean(pack(figs)), separators=(',', ':')),
                         grid=list(grid.items()) if grid else None, grid_bands=gb, cad=cad, label=labels[k])
    open(f'{d}/report.html', 'w').write(page)
    data = dict(scope=sc.name, cadence=cad, start=iso(a0, '%Y-%m-%dT%H:%M:%SZ'), stop=iso(a1, '%Y-%m-%dT%H:%M:%SZ'), partial=partial,
                generated=generated, columns=cols, metrics={c: e for c, e in zip(cols, evs)}, headline=head, tubes=grid)
    json.dump(clean(data), open(f'{d}/data.json', 'w'))
    n_groups = sum(sc.n_groups(b, a0, a1e) for b in sc.bands)
    av = [e['archive_frac']['value'] for e in evs if 'archive_frac' in e and np.isfinite(e['archive_frac'].get('value', np.nan))]
    arch = float(np.mean(av)) if av else np.nan
    # tube-grid summary (worst status per band) for the combined report
    summ = {}
    for b, e in zip(cols, evs):
        sts = [x['status'] for kk, x in e.items() if isinstance(x, dict) and MDIR.get(kk, 0)]
        worst = next((s for s in ('worse', 'watch', 'weather', 'better', 'normal') if s in sts), 'info')
        summ[b] = (worst, fmt('net', e.get('net', {}).get('value')), fmt('archive_frac', e.get('archive_frac', {}).get('value')))
    return dict(label=f'{cad} / {labels[k]}', cadence=cad, interval=labels[k], rel_path=f'{cad}/{labels[k]}/report.html', partial=partial,
                n_groups=n_groups, archive=fmt('archive_frac', arch), pwv=fmt('pwv', pwv_e.get('value', np.nan)),
                n_worse=n_worse, n_weather=n_weather, n_wafer=len(wn)), summ


def intervals(cad, start, stop):
    """Sunday weeks / calendar months from start; the last one may end after stop (partial)."""
    out, a = [], dt.datetime.strptime(start, '%Y-%m-%d').replace(tzinfo=UTC)
    while a.timestamp() < stop:
        b = a + dt.timedelta(days=7) if cad == 'weekly' else (a.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        out.append((a.timestamp(), b.timestamp()))
        a = b
    return out


def write_indexes(root, sc, entries):
    allr = sorted(entries, key=lambda r: (r['cadence'], r['interval']), reverse=True)
    man = []
    for cad in ('weekly', 'monthly'):
        rs = [r for r in allr if r['cadence'] == cad]
        if rs:
            man.append(dict(rs[0], label=f'{cad} / latest'))
            man += rs
    json.dump(clean(man), open(f'{root}/{sc.name}/manifest.json', 'w'), indent=1)
    blocks = [dict(title=cad.capitalize(), rows=[dict(r, href=r['rel_path']) for r in allr if r['cadence'] == cad]) for cad in ('weekly', 'monthly')]
    open(f'{root}/{sc.name}/index.html', 'w').write(INDEX.render(title=f'LAT {sc.name} data-quality reports', css=CSS, color=sc.color, up=True,
                                                                  blocks=[b for b in blocks if b['rows']]))
    return man


# ------------------------------------------------------------------ driver

SCOPES = {}
PLAN = {}
ARGS = {}


def run_scope(name, grids=None):
    sc = SCOPES[name]
    entries, summ = [], {}
    for cad, ivs in PLAN.items():
        labels = [f'{d8(a)}_{d8(b)}' for a, b in ivs]
        for k, (a0, a1) in enumerate(ivs):
            grid = grids.get((cad, labels[k])) if grids else None
            r, s = render(sc, cad, a0, a1, labels, k, ARGS['root'], ARGS['generated'], grid)
            entries.append(r)
            summ[(cad, labels[k])] = s
    man = write_indexes(ARGS['root'], sc, entries)
    print(f'done {name}: {len(entries)} reports', flush=True)
    return name, man, summ


def main():
    global APEX_T, APEX_P, PLAN
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--weekly-start', default='2026-06-07', help='a Sunday (YYYY-MM-DD)')
    ap.add_argument('--monthly-start', default='2026-06-01')
    ap.add_argument('--cadence', nargs='+', default=['weekly', 'monthly'], choices=['weekly', 'monthly'])
    ap.add_argument('--scopes', nargs='+', help='subset of scopes (combined, tube names); default all')
    ap.add_argument('--nproc', type=int, default=14)
    args = ap.parse_args()
    generated = dt.datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')
    D = C.load()
    APEX_T, APEX_P = D['apex']
    info, rows = D['info'], D['rows']
    # cut steps that cut anything (> 0.01% of starting detectors) since the ASO start, largest first
    lab = C.step_labels(D['detcols'])
    tot = np.zeros(len(lab) - 1)
    n0 = 0.0
    for r in rows:
        if r['ok'] and r['t'] >= BASE:
            tot += np.maximum(np.nan_to_num(-np.diff(r['nd'])), 0)
            n0 += r['n0']
    build_catalogue([(int(i) + 1, lab[i + 1]) for i in np.argsort(-tot) if tot[i] / n0 > 1e-4])
    print('cut steps:', [l for _, l in CUT_STEPS], flush=True)
    # loss reason per lost group (errlog), loaded detectors per group
    lost = {(r['o'], r['w'], r['b']) for r in rows if not r['ok']}
    err = C.read_errlog(lost)
    steps = {k for k, _ in LOSS}
    loss_of = {}
    for k in lost:
        cause = err[k][1] if k in err else None
        if cause is None:
            loss_of[k] = 'not_attempted'
        elif cause.startswith('LoaderError'):
            loss_of[k] = 'no_metadata'
        elif cause.startswith('crash'):
            loss_of[k] = 'crash'
        else:
            st = cause.split(':', 1)[1].strip()
            loss_of[k] = st if st in steps else 'other_step'
    print('loss reasons:', collections.Counter(loss_of.values()).most_common(), flush=True)
    lc = sqlite3.connect(f'file:{C.LOADED}?mode=ro', uri=True)
    loaded = {(o, w, b): n for o, w, b, n in lc.execute('select obs_id, wafer, band, n_dets_loaded from loaded')}
    # designed per tube per month, and the UFM in each slot (most common in ASO)
    tube_ufm = collections.defaultdict(set)
    slot_ufm = collections.defaultdict(collections.Counter)
    for o in D['ids']:
        ws = [s.strip() for s in (info[o][4] or '').split(',')]
        st = [s.strip() for s in (info[o][5] or '').split(',')]
        for s in st:
            if s:
                tube_ufm[(C.month_key(info[o][0]), info[o][2])].add(s)
        if info[o][0] >= BASE and len(ws) == len(st):
            for w, s in zip(ws, st):
                if w and s:
                    slot_ufm[(info[o][2], w)][s.replace('ufm_', '')] += 1
    ufm_of = {k: c.most_common(1)[0][0] for k, c in slot_ufm.items()}
    tubes = sorted({r['tube'] for r in rows})
    want = set(args.scopes) if args.scopes else None
    if want is None or 'combined' in want:
        SCOPES['combined'] = Scope('combined', D, rows, C.BANDS, D['ndes'], loaded, loss_of, ufm_of)
    for j, t in enumerate(tubes):
        if want is not None and t not in want and 'combined' not in want:
            continue
        bands = sorted({r['b'] for r in rows if r['tube'] == t}, key=C.BANDS.index)
        nd = {}
        for (mk, tt), u in tube_ufm.items():
            if tt == t:
                for b in bands:
                    nd[(mk, b)] = NPER * len(u)
        SCOPES[t] = Scope(t, D, [r for r in rows if r['tube'] == t], bands, nd, loaded, loss_of, ufm_of)
        SCOPES[t].color = TUBE_PAL[j % len(TUBE_PAL)]
    del D, rows
    print('scopes:', list(SCOPES), flush=True)
    PLAN = {c: intervals(c, args.weekly_start if c == 'weekly' else args.monthly_start, DATA_END) for c in args.cadence}
    ARGS.update(root=args.root, generated=generated)
    os.makedirs(args.root, exist_ok=True)
    tube_names = [s for s in SCOPES if s != 'combined']
    # tubes first (in parallel), then the combined view with their grid
    res = []
    if tube_names:
        with mp.get_context('fork').Pool(min(args.nproc, len(tube_names))) as pool:
            res = pool.map(run_scope, tube_names)
    mans = {n: m for n, m, _ in res}
    grids = collections.defaultdict(collections.OrderedDict)
    for n, _, summ in sorted(res, key=lambda x: x[0]):
        for key, s in summ.items():
            grids[key][n] = s
    if 'combined' in SCOPES:
        n, m, _ = run_scope('combined', grids)
        mans[n] = m
    order = (['combined'] if 'combined' in mans else []) + sorted(n for n in mans if n != 'combined')
    top = []
    for n in order:
        top.append(dict(title=f'<a href="{n}/index.html">{"All tubes (one column per band)" if n == "combined" else n}</a>'
                        + ('' if n == 'combined' else f' <small>({", ".join(SCOPES[n].bands)})</small>'),
                        text=' · '.join(f'latest {r["cadence"]}: <a href="{n}/{r["rel_path"]}">{r["interval"]}</a>'
                                        f'{" (partial)" if r.get("partial") else ""} ({r["n_worse"]} worse, {r["n_weather"]} weather)'
                                        for r in mans[n] if r['label'].endswith('latest'))))
    open(f'{args.root}/index.html', 'w').write(INDEX.render(
        title='LAT full/v1 (lat_20261130) data-quality reports', css=CSS, color='#172B4D', up=False, blocks=top,
        intro='Weekly (Sunday to Sunday, UTC) and monthly reports for all LAT tubes together (one column per band) and per optics tube, '
              'laid out as the ISO-SAT reports. Each quantity from the lat_20261130 data summary is compared with its own history since '
              f'the ASO start. Noise is in relcal-pW (no abscal), so there is no K_CMB NET or map depth. Generated {generated}.'))
    print('wrote', args.root, flush=True)


if __name__ == '__main__':
    main()
