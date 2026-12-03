#!/usr/bin/env python3
"""Weekly / monthly SAT data-quality reports: the wiki page's quantities, this interval vs history.

Two steps:

  build    (heavy: reads the per-detector noise aggregation; run in a SLURM job)
      Long-term archive per platform in <root>/longterm/<platform>/:
        wiki.json     weekly and per-observation yield, mapping efficiency, NET, array NET,
                      map depth and the three observing-efficiency curves, made by the same
                      function as the wiki page (generate_yield_and_efficiency_plots.py), with
                      Sunday-to-Sunday UTC weeks.
        fp_dethours.npz
                      per detector and UTC day, seconds of CMB observation in which it survived
                      preprocessing (noise-aggregation valid entries; obsdb durations), with xi/eta from
                      the context's det_match + focal_plane. The reports draw it as a focal-plane map of
                      (detector-hours / observing hours) / median, per interval ("--only fp" builds just this).
  render   (light)
      Reads wiki.json plus the stats DB, attrition CSV, loaded-dets sweep, obsdb and the APEX
      PWV archive, and writes
        <root>/index.html, <root>/<platform|combined>/{index.html,manifest.json},
        <root>/<platform|combined>/<weekly|monthly>/<YYYYMMDD>_<YYYYMMDD>/{report.html,data.json}
      (layout of sotodlib's site_pipeline/generate_reports.py).

Every number is shown as: this interval | usual range (median and 5-95% of every earlier window
of the same length since the platform's baseline start) | expected at this interval's PWV |
status (normal / weather / worse / better). Plots draw all history.

    python3 sat_quality_reports.py build  --platforms satp1 satp2 satp3
    python3 sat_quality_reports.py render --weekly-start 2026-09-27 --monthly-start 2026-08-01
"""

import argparse
import datetime as dt
import html
import glob
import json
import os
import re
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
from jinja2 import Template

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sat_recent_vs_history as S  # noqa: E402

PLOTLY_JS = 'https://cdn.plot.ly/plotly-2.35.2.min.js'
ROOT = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/cuts_stats/quality_reports'
LONGTERM_ROOT = ROOT                  # where `build` writes longterm/<platform>/wiki.json
DAY = 86400.0
WEEK = 7 * DAY
UTC = dt.timezone.utc
NDES = 6020.0
FS = 200.0
MIN_DATA_FRAC = 0.5                   # past windows with less than this fraction of the usual data volume are not "usual"
PWV_MAX = 4.0                         # PWV axis top; higher values are drawn as ▲ at the top
BANDS = {p: c['bands'] for p, c in S.PLATFORMS.items()}
DASH = {0: 'solid', 1: 'dot'}


def ts(s):
    return dt.datetime.strptime(s, '%Y-%m-%d').replace(tzinfo=UTC).timestamp()


def iso(t, fmt='%Y-%m-%d'):
    return dt.datetime.fromtimestamp(t, UTC).strftime(fmt)


def d8(t):
    return iso(t, '%Y%m%d')


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (pd.Timestamp, dt.datetime)):
        return o.isoformat()
    return o


# ================================================================== build (heavy)

def build_longterm(p, root):
    """wiki.json for one platform, from the wiki page's own figure function."""
    os.environ['TZ'] = 'UTC'
    time.tzset()
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    import generate_yield_and_efficiency_plots as Y
    Y.WEEK_ANCHOR = 6                               # Sunday weeks, as in sotodlib's reports
    Y.NET_BENCHMARKS = Y.NET_BENCHMARK_SETS['deck']
    # observations after the static obsdbs (2026-11-02): duration from the tracked obsdb, PWV from the APEX
    # archive (median over the observation, as everywhere else in these reports)
    Y.DURATION_FALLBACK_OBSDB = {p: f'{S.META}/{p}/{p}_obsdb_240911m_local.sqlite'}
    pt, pp = S.load_pwv(ts('2024-06-01'), time.time())

    def pwv_fallback(obs_id, t0, dur):
        v = S.obs_pwv(np.array([float(t0)]), np.array([float(dur)]), pt, pp)[0]
        return float(v) if np.isfinite(v) else None
    Y.PWV_FALLBACK = pwv_fallback
    import matplotlib.pyplot as plt
    ver = f'{p}_260702'
    work = f'/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/qr_work/{ver}'
    os.makedirs(f'{work}/analysis', exist_ok=True)
    # A directory of links, read-only use of the files: the production noise aggregation plus the
    # weekly calibrated supplements (weekly/weekly_cmb.py), which the wiki loader merges.
    agg = f'{work}/aggregation'
    if os.path.islink(agg):
        os.remove(agg)                                  # older layout: one link to production aggregation/
    os.makedirs(agg, exist_ok=True)
    for f in os.listdir(agg):
        if os.path.islink(f'{agg}/{f}'):
            os.remove(f'{agg}/{f}')
    for src in (glob.glob(f'{S.CUTS}/{ver}/aggregation/noise_aggregation_*.h5')
                + glob.glob(f'/scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly/cmb/{p}/noise_aggregation_*_cmb_*.h5')):
        os.symlink(src, f'{agg}/{os.path.basename(src)}')
    db = f'{S.CUTS}/{ver}/databases/iso_v4_{ver}.sqlite'
    pd_ = Y.generate_detector_yield_and_efficiency_plots(db, p, ver, output_dir=f'{work}/analysis/{p}')
    plt.close('all')
    epoch = lambda x: x.timestamp() if hasattr(x, 'timestamp') else float(x)
    out = {'platform': p, 'built': dt.datetime.now(UTC).isoformat(), 'week_anchor': 'sunday', 'bands': {}}
    for band in BANDS[p]:
        b = {}
        y = pd_.get('yield', {}).get(band)
        if y:
            b['yield'] = dict(obs_t=[epoch(t) for t in y['obs_times']], obs=list(map(float, y['obs_yield'])),
                              week=[epoch(t) for t in y['week_dates']], val=list(map(float, y['week_yield'])))
        e = pd_.get('efficiency', {}).get(band)
        if e:
            for k in ('curve1', 'curve2', 'curve3'):
                b[f'obs_eff_{k}'] = dict(week=[epoch(t) for t in e[k]['dates']], val=list(map(float, e[k]['eff'])))
        w = pd_.get('white_noise', {}).get(band)
        if w:
            b['net'] = dict(obs_t=[epoch(t) for t in w['obs_times']], obs=list(map(float, w['obs_wn'])),
                            week=[epoch(t) for t in w['week_dates']], val=list(map(float, w['week_wn'])))
        a = pd_.get('array_net', {}).get(band)
        if a:
            b['array_net'] = dict(obs_t=[epoch(t) for t in a['obs_times']], obs=list(map(float, a['obs_an'])),
                                  week=[epoch(t) for t in a['week_dates']], val=list(map(float, a['week_an'])))
        d = pd_.get('map_depth', {}).get(band)
        if d:
            b['depth'] = dict(week=[epoch(t) for t in d['week_times']], val=list(map(float, d['week_values'])))
        m = pd_.get('mapping_efficiency', {}).get(band)
        if m:
            b['map_eff'] = dict(week=[epoch(t) for t in m['week_dates']], val=list(map(float, m['week_eff'])))
        nb = Y.NET_BENCHMARKS.get(band, {})
        b['targets'] = dict(net=(nb.get('baseline'), nb.get('goal')))
        if nb.get('baseline'):
            b['targets']['array_net'] = (nb['baseline'] / np.sqrt(NDES * 0.7), nb['goal'] / np.sqrt(NDES * 0.8))
            b['targets']['depth'] = (float(Y.map_depth_from_net(nb['baseline'], 0.7)), float(Y.map_depth_from_net(nb['goal'], 0.8)))
        out['bands'][band] = b
    d = f'{root}/longterm/{p}'
    os.makedirs(d, exist_ok=True)
    json.dump(clean(out), open(f'{d}/wiki.json', 'w'))
    print(f'{p}: wiki.json with {", ".join(f"{b}: {sorted(v)}" for b, v in out["bands"].items())}')


# ================================================================== per-detector detector-hours (focal-plane map)

# det_match and focal_plane versions of the 260702 contexts (iso-sat v4 contexts/<platform>/use_this_local_*.yaml)
FP_META = {'satp1': ('satp1_det_match_260416m', 'satp1_focal_plane_250810r1'),
           'satp2': ('satp2_det_match_260416m', 'satp2_focal_plane_250810r1'),
           'satp3': ('satp3_det_match_241031m', 'satp3_focal_plane_250810r1')}
WEEKLY_CMB = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly/cmb'


def _readout_to_det(p):
    """readout_id -> det_id. The context's det_match wins; other versions fill readout ids it does not have."""
    import h5py
    files = sorted(glob.glob(f'{S.META}/{p}/manifests/det_match/*/assignment.h5'),
                   key=lambda f: os.path.basename(os.path.dirname(f)) == FP_META[p][0])
    m = {}
    for f in files:
        with h5py.File(f, 'r') as h:
            def visit(name, o):
                if isinstance(o, h5py.Dataset) and o.dtype.names and 'dets:readout_id' in o.dtype.names:
                    a = o[()]
                    m.update((r, d) for r, d in zip(a['dets:readout_id'], a['dets:det_id']) if d != b'NO_MATCH')
            h.visititems(visit)
    return m


def _det_positions(p):
    """det_id -> (ufm, xi, eta) [rad] from the context's focal_plane (time-ordered entries, later wins)."""
    import h5py
    pos = {}
    with h5py.File(f'{S.META}/{p}/manifests/focal_plane/{FP_META[p][1]}/focal_plane.h5', 'r') as h:
        def visit(name, o):
            if isinstance(o, h5py.Dataset) and name.endswith('/focal_plane'):
                a = o[()]
                ufm = name.split('/')[-2]
                ok = np.isfinite(a['xi']) & np.isfinite(a['eta'])
                pos.update((d, (ufm, float(x), float(e))) for d, x, e in zip(a['dets:det_id'][ok], a['xi'][ok], a['eta'][ok]))
        for k in sorted(h, key=float):
            h[k].visititems(visit)
    return pos


def build_fp_dethours(p, root):
    """Per detector and UTC day: seconds of CMB observation in which the detector survived preprocessing.

    A detector counts for an (obs, wafer) group when it is a valid entry of the noise aggregation (the same
    detectors the wiki's yield and NET use: production file plus the weekly K_CMB supplements, production wins).
    The group's duration is the observation's obsdb duration; groups come from the stats DB (total_samples > 0). Written to longterm/<p>/fp_dethours.npz,
    per band: the detector template (every optical detector of the band in the focal plane of each UFM seen),
    sparse (detector, day, seconds) cells, CMB observing seconds per day, and which UFMs had data each day.
    """
    import h5py
    t0 = time.time()
    r2d, pos = _readout_to_det(p), _det_positions(p)
    con = sqlite3.connect(f'file:{S.CUTS}/{p}_260702/databases/iso_v4_{p}_260702.sqlite?mode=ro', uri=True)
    db = pd.read_sql_query('select obs_id, wafer, band, timestamp from obs where total_samples > 0', con)
    # total_samples counts detector-samples; the observation length comes from the obsdb
    oc = sqlite3.connect(f'file:{S.META}/{p}/{p}_obsdb_240911m_local.sqlite?mode=ro', uri=True)
    dur = pd.read_sql_query('select obs_id, duration as dur from obs', oc)
    db = db.merge(dur, on='obs_id', how='inner')
    db['day'] = (db['timestamp'] // DAY).astype(np.int32)
    out, log = {}, []
    for b in BANDS[p]:
        main = f'{S.CUTS}/{p}_260702/aggregation/noise_aggregation_{b}_cmb.h5'
        if not os.path.exists(main):
            main = f'{S.CUTS}/{p}_260702/aggregation/noise_aggregation_{b}.h5'
        files = [main] + sorted(glob.glob(f'{WEEKLY_CMB}/{p}/noise_aggregation_{b}_cmb_*.h5'))
        seen, frames = set(), []
        for f in files:
            if not os.path.exists(f):
                continue
            with h5py.File(f, 'r') as h:
                oid = h['obs_ids'][:].astype(str)
                ows = h['obs_wafers'][:].astype(str)
                s, e = h['obs_starts'][:], h['obs_ends'][:]
                rid, valid = h['det_ids'][:], h['valid'][:]
            gi = np.full(len(rid), -1, dtype=np.int64)
            for k, (o, w, a, z) in enumerate(zip(oid, ows, s, e)):
                if z > a and (o, w) not in seen:
                    seen.add((o, w))
                    gi[a:z] = k
            sel = (gi >= 0) & valid
            codes, uniq = pd.factorize(rid[sel])
            det = np.array([r2d.get(u, b'').decode() for u in uniq], dtype=object)[codes]
            frames.append(pd.DataFrame(dict(obs_id=oid[gi[sel]], wafer=ows[gi[sel]], det_id=det)))
        if not frames:
            continue
        d = pd.concat(frames, ignore_index=True)
        n_rows, n_nomatch = len(d), int((d['det_id'] == '').sum())
        d = d.merge(db[db['band'] == b][['obs_id', 'wafer', 'dur', 'day']], on=['obs_id', 'wafer'], how='inner')
        n_nodur = n_rows - len(d)
        ufms = sorted({pos[k.encode()][0] for k in d['det_id'].unique() if k and k.encode() in pos})
        tmpl = sorted(k.decode() for k, v in pos.items() if v[0] in ufms and f'_{b}_' in k.decode())
        tix = {k: i for i, k in enumerate(tmpl)}
        d['ti'] = d['det_id'].map(tix)
        n_nopos = int((d['ti'].isna() & (d['det_id'] != '')).sum())
        d = d.dropna(subset=['ti'])
        cells = d.groupby([d['ti'].astype(np.int32), 'day'])['dur'].sum()
        uf = np.array([pos[k.encode()][0] for k in tmpl])
        uday = pd.DataFrame(dict(u=uf[d['ti'].astype(int).to_numpy()], day=d['day'].to_numpy())).drop_duplicates()
        obs = db[db['band'] == b].groupby('obs_id').agg(day=('day', 'first'), dur=('dur', 'max'))
        od = obs.groupby('day')['dur'].sum()
        out.update({f'{b}_det_id': np.array(tmpl), f'{b}_ufm': uf,
                    f'{b}_xi': np.array([pos[k.encode()][1] for k in tmpl], np.float32),
                    f'{b}_eta': np.array([pos[k.encode()][2] for k in tmpl], np.float32),
                    f'{b}_cell_det': cells.index.get_level_values(0).to_numpy(np.int32),
                    f'{b}_cell_day': cells.index.get_level_values(1).to_numpy(np.int32),
                    f'{b}_cell_s': cells.to_numpy(np.float32),
                    f'{b}_obs_day': od.index.to_numpy(np.int32), f'{b}_obs_s': od.to_numpy(np.float64),
                    f'{b}_ufm_day_u': uday['u'].to_numpy().astype(str), f'{b}_ufm_day_d': uday['day'].to_numpy(np.int32)})
        log.append(f'{b}: {n_rows:,} valid det-group rows, {n_nomatch:,} readout ids without det_match, {n_nopos:,} without a '
                   f'focal-plane position, {n_nodur:,} without a stats-DB group or obsdb duration; {len(tmpl):,} template dets on {len(ufms)} UFMs, '
                   f'{len(cells):,} cells')
    dd = f'{root}/longterm/{p}'
    os.makedirs(dd, exist_ok=True)
    np.savez_compressed(f'{dd}/fp_dethours.npz', **out)
    print(f'{p}: fp_dethours.npz ({time.time() - t0:.0f} s)\n  ' + '\n  '.join(log), flush=True)


_FP = {}


def fp_data(p):
    if p not in _FP:
        f = f'{LONGTERM_ROOT}/longterm/{p}/fp_dethours.npz'
        _FP[p] = dict(np.load(f)) if os.path.exists(f) else None
    return _FP[p]


_FPL = {}


def fp_loaded(p):
    """longterm/<p>/fp_loaded.npz from fp_loaded_build.py: (template det, day) cells where the detector was loaded
    (in the dets axis of an init-archive group). None if it has not been built."""
    if p not in _FPL:
        f = f'{LONGTERM_ROOT}/longterm/{p}/fp_loaded.npz'
        _FPL[p] = dict(np.load(f)) if os.path.exists(f) else None
    return _FPL[p]


FP_NOT_LOADED = '#7b3294'
FP_MIN_HOURS = 10                     # fewer CMB observing hours in an interval: no map (fractions are 0 or 1 per obs)
FP_SCALE = [[0.0, '#b2182b'], [0.25, '#ef8a62'], [0.5, '#d9d9d9'], [0.75, '#67a9cf'], [1.0, '#2166ac']]


def fig_fp_map(p, a0, a1):
    """Per detector: (detector-hours / CMB observing hours in the interval) / median over the band's detectors."""
    z = fp_data(p)
    if z is None:
        return None, ''
    d0, d1 = int(a0 // DAY), int(np.ceil(a1 / DAY))
    bands = [b for b in BANDS[p] if f'{b}_det_id' in z]
    tr, notes, lay = [], [], {}
    for j, b in enumerate(bands):
        od = z[f'{b}_obs_day']
        T = z[f'{b}_obs_s'][(od >= d0) & (od < d1)].sum()
        if T < FP_MIN_HOURS * 3600:
            if T > 0:
                notes.append(f'{b}: only {T / 3600:.1f} h of CMB observations, too few for a map')
            continue
        ud = z[f'{b}_ufm_day_d']
        active = np.unique(z[f'{b}_ufm_day_u'][(ud >= d0) & (ud < d1)])
        uf = z[f'{b}_ufm']
        t = np.isin(uf, active)
        cd = z[f'{b}_cell_day']
        m = (cd >= d0) & (cd < d1)
        sec = np.bincount(z[f'{b}_cell_det'][m], weights=z[f'{b}_cell_s'][m], minlength=len(uf))
        frac = sec / T
        pos = t & (frac > 0)
        if not pos.any():
            continue
        med = float(np.median(frac[pos]))
        ratio = frac / med
        xi, eta = np.degrees(z[f'{b}_xi']), np.degrees(z[f'{b}_eta'])
        ax = '' if j == 0 else str(j + 1)
        never = t & (frac == 0)
        # split the never-kept detectors by whether they were loaded at all, if fp_loaded.npz covers the interval
        zl, loaded = fp_loaded(p), None
        if zl is not None and len(zl.get(f'{b}_load_day', [])):
            ldd = zl[f'{b}_load_day']
            last_obs = od[(od >= d0) & (od < d1)].max()
            if ldd.max() >= last_obs:
                loaded = np.zeros(len(uf), bool)
                loaded[zl[f'{b}_load_det'][(ldd >= d0) & (ldd < d1)]] = True
        first = not tr                # the first band drawn carries the legend entries
        layers = [(pos, dict(marker=dict(size=4, color=np.round(ratio[pos], 3).tolist(), coloraxis='coloraxis'),
                             name='kept (colour: × median)', legendgroup='kept', showlegend=first))]
        if loaded is None:
            layers.append((never, dict(marker=dict(size=3, color='#525252', symbol='x-thin', line=dict(width=1, color='#525252')),
                                       name='never kept', legendgroup='never', showlegend=first)))
        else:
            layers += [(never & loaded, dict(marker=dict(size=5, color='black', symbol='x-thin', line=dict(width=1.2, color='black')),
                                             name='never kept: loaded, cut every time', legendgroup='cut', showlegend=first)),
                       (never & ~loaded, dict(marker=dict(size=6, color=FP_NOT_LOADED, symbol='cross-thin',
                                                          line=dict(width=1.2, color=FP_NOT_LOADED)),
                                              name='never kept: never loaded', legendgroup='notloaded', showlegend=first))]
        cd_ = np.stack([z[f'{b}_det_id'], uf, np.round(sec / 3600, 1), np.round(100 * frac, 1), np.round(ratio, 2)], axis=1)
        for sel, kw in layers:
            if sel.any() or first:
                tr.append(dict(type='scattergl', mode='markers', x=np.round(xi[sel], 3).tolist(), y=np.round(eta[sel], 3).tolist(),
                               xaxis=f'x{ax}', yaxis=f'y{ax}', customdata=cd_[sel].tolist(),
                               hovertemplate='%{customdata[0]} (%{customdata[1]})<br>%{customdata[2]} det-h, %{customdata[3]}% of the '
                                             'interval<br>%{customdata[4]} × median<extra>' + b + '</extra>', **kw))
        lay[f'xaxis{ax}'] = dict(title=f'{b}: xi [deg]', domain=[j / len(bands) + 0.02, (j + 1) / len(bands) - 0.04],
                                 zeroline=False, gridcolor='#eee')
        lay[f'yaxis{ax}'] = dict(title='eta [deg]' if j == 0 else '', scaleanchor=f'x{ax}', zeroline=False, gridcolor='#eee',
                                 anchor=f'x{ax}')
        per = pd.DataFrame(dict(u=uf[t], r=ratio[t])).groupby('u')['r'].agg(['median', lambda x: np.mean(x < 0.5)])
        per.columns = ['med', 'low']
        bad = per[(per['med'] < 0.7) | (per['low'] > 0.5)]
        notes.append(f'{b}: median detector kept {100 * med:.0f}% of the {T / 3600:.0f} h; '
                     f'{100 * np.mean(ratio[t] < 0.5):.0f}% of detectors below 0.5× median, {int(never.sum())} never kept'
                     + (f' ({int((never & loaded).sum())} loaded but cut every time, {int((never & ~loaded).sum())} never loaded)'
                        if loaded is not None else '')
                     + (('; low wafers: ' + ', '.join(f'{u} (median {r.med:.2f}×, {100 * r.low:.0f}% below 0.5×)'
                                                      for u, r in bad.iterrows())) if len(bad) else ''))
    if not tr:
        return None, ''
    lay.update(height=520, margin=dict(l=60, r=20, t=30, b=90), plot_bgcolor='white', showlegend=True,
               legend=dict(orientation='h', x=0, y=-0.13, xanchor='left', yanchor='top', itemsizing='constant'),
               coloraxis=dict(colorscale=FP_SCALE, cmin=0, cmax=2,
                              colorbar=dict(title=dict(text='× median', side='right'), thickness=10)))
    return dict(data=tr, layout=lay), '; '.join(notes)


# ================================================================== per-group data (light)

def load_platform(p, stop):
    st, od, _ = S.build(p, stop, S.CUTS + '/{p}_260702/databases/iso_v4_{p}_260702.sqlite')
    con = sqlite3.connect(f'file:{S.CUTS}/{p}_260702/databases/loaded_dets_{p}.sqlite?mode=ro', uri=True)
    ld = pd.read_sql_query('select obs_id, wafer, band, n_dets_loaded, duration as ld_dur from loaded', con)
    st = st.merge(ld, on=['obs_id', 'wafer', 'band'], how='left')
    st = st.merge(od[['obs_id', 'duration']], on='obs_id', how='left')
    st['in_init'] = (np.isfinite(st['start']) & (st['start'] > 0)).astype(float)
    tot = np.nan_to_num(st['total_samples'].to_numpy(dtype=float))
    st['det_s_map'] = np.where(st['archived'] > 0, tot / FS, 0.0)
    st['acq_s'] = np.where(st['in_init'] > 0, np.nan_to_num(st['start']) * np.nan_to_num(st['duration']), 0.0)
    st['loaded_s'] = np.nan_to_num(st['n_dets_loaded']) * np.nan_to_num(st['duration'])
    # PWV < 2 mm and N dets per obs-band > 10 filter (wiki section 2.1b), per (obs, band)
    nb = st.groupby(['obs_id', 'band'])['final'].transform(lambda x: np.nansum(x))
    st['filt_pwv'] = (st['pwv'] >= 2.0).astype(float)
    st['filt_dets'] = (nb <= 10).astype(float)
    st['filt_any'] = ((st['filt_pwv'] > 0) | (st['filt_dets'] > 0)).astype(float)
    obs_lost = st.groupby(['obs_id'])['archived'].transform('max') == 0
    st['obs_all_lost'] = obs_lost.astype(float)
    wiki_f = f'{LONGTERM_ROOT}/longterm/{p}/wiki.json'
    wiki = json.load(open(wiki_f)) if os.path.exists(wiki_f) else None
    return dict(st=st.sort_values('t').reset_index(drop=True), od=od, wiki=wiki)


def group_arrays(g):
    """metric -> (v, w): value of a set of groups = sum(w v) / sum(w)."""
    A = S.group_arrays(g)
    one = np.ones(len(g))
    ii, ar = g['in_init'].to_numpy(), g['archived'].to_numpy()
    A['reached_init'] = (ii, one)
    A['lost_before_init'] = (1 - ii, one)
    A['lost_init_to_proc'] = (ii * (1 - ar), one)
    A['total_cut'] = (A['start_frac'][0] - A['yield'][0], A['start_frac'][1])
    acq, dsm, lo = g['acq_s'].to_numpy(), g['det_s_map'].to_numpy(), g['loaded_s'].to_numpy()
    A['retention'] = (np.where(acq > 0, dsm / np.where(acq > 0, acq, 1), 0), np.where(ar > 0, acq, 0))
    A['preproc_eff'] = (np.where(lo > 0, dsm / np.where(lo > 0, lo, 1), 0), lo)
    A['preproc_eff_arch'] = (np.where(lo > 0, dsm / np.where(lo > 0, lo, 1), 0), np.where(ar > 0, lo, 0))
    for k in ('filt_any', 'filt_pwv', 'filt_dets', 'obs_all_lost'):
        A[k] = (g[k].to_numpy(), one)
    return A


# calendar-time metrics: sum over the window divided by its length (per band, per week)
CAL = {'det_hours_acq': ('acq_s', 3600.0), 'det_hours_ret': ('det_s_map', 3600.0), 'loading_obs': ('loaded_s', None)}

# ------------------------------------------------------------------ metric catalogue (wiki sections)
# key, label, section, source ('wiki' weekly series | 'group' pooled | 'cal' per-time | 'obs'), direction, unit
M = [
    ('obs_count', 'CMB observations / week', '1.1', 'obs', -1, 'n'),
    ('obs_hours', 'Data acquired (h / week)', '1.1', 'obs', -1, 'h'),
    ('duty', 'Duty cycle', '1.1', 'obs', -1, '%'),
    ('yield', 'Detector yield', '1.2', 'wiki', -1, 'frac%'),
    ('map_eff', 'Mapping efficiency', '1.2', 'wiki', -1, '%'),
    ('net', 'Per-detector NET [µK√s]', '1.2', 'wiki', +1, 'f1'),
    ('array_net', 'Array NET [µK√s]', '1.2', 'wiki', +1, 'f2'),
    ('depth', 'Map depth [µK·arcmin]', '1.2', 'wiki', +1, 'f1'),
    ('flag_total', 'Samples flagged', '1.2', 'group', +1, 'frac%'),
    ('reached_init', 'Reached init archive', '2.1', 'group', -1, 'frac%'),
    ('archive_frac', 'Reached proc archive', '2.1', 'group', -1, 'frac%'),
    ('lost_before_init', 'Lost before init', '2.1', 'group', +1, 'frac%'),
    ('lost_init_to_proc', 'Lost init → proc', '2.1', 'group', +1, 'frac%'),
    ('obs_all_lost', 'Observations with every group lost', '2.1', 'group', +1, 'frac%'),
    ('lost_noise', '<code>noise</code>', '2.1a', 'group', +1, 'frac%'),
    ('lost_noisy_subscan_flags', '<code>noisy_subscan_flags</code>', '2.1a', 'group', +1, 'frac%'),
    ('lost_cut_bad_dist', '<code>cut_bad_dist</code>', '2.1a', 'group', +1, 'frac%'),
    ('lost_ptp_flags', '<code>ptp_flags</code>', '2.1a', 'group', +1, 'frac%'),
    ('lost_other_step', 'other steps', '2.1a', 'group', +1, 'frac%'),
    ('lost_no_metadata', 'LoaderError: no metadata', '2.1a', 'group', +1, 'frac%'),
    ('lost_crash', 'crash', '2.1a', 'group', +1, 'frac%'),
    ('lost_not_attempted', 'not attempted / not in logs', '2.1a', 'group', +1, 'frac%'),
    ('filt_any', 'Excluded by PWV &lt; 2 mm and N_dets &gt; 10', '2.1b', 'group', +1, 'frac%'),
    ('filt_pwv', '… of which PWV ≥ 2 mm', '2.1b', 'group', 0, 'frac%'),
    ('filt_dets', '… of which N_dets ≤ 10', '2.1b', 'group', +1, 'frac%'),
    ('start_frac', 'Starting', '2.2', 'group', -1, 'frac%'),
    ('total_cut', 'Total cut', '2.2', 'group', +1, 'frac%'),
    ('yield_g', 'Final yield (per wafer)', '2.2', 'group', -1, 'frac%'),
    ('cut_noise', '<code>noise</code>', '2.2a', 'group', +1, 'frac%'),
    ('cut_noisy_subscan_flags', '<code>noisy_subscan</code>', '2.2a', 'group', +1, 'frac%'),
    ('cut_ptp_flags', '<code>ptp_flags</code>', '2.2a', 'group', +1, 'frac%'),
    ('cut_detcal_nan_cuts', '<code>detcal_nan_cuts</code>', '2.2a', 'group', +1, 'frac%'),
    ('cut_dark_dets', '<code>dark_dets</code>', '2.2a', 'group', +1, 'frac%'),
    ('cut_fp_flags', '<code>fp_flags</code>', '2.2a', 'group', +1, 'frac%'),
    ('cut_cut_bad_dist', '<code>cut_bad_dist</code>', '2.2a', 'group', +1, 'frac%'),
    ('cut_det_bias_flags', '<code>det_bias_flags</code>', '2.2a', 'group', +1, 'frac%'),
    ('cut_trends', '<code>trends</code>', '2.2a', 'group', +1, 'frac%'),
    ('flag_noisy_subscan', '<code>noisy_subscan</code>', '2.3', 'group', +1, 'frac%'),
    ('flag_turnaround', '<code>turnaround</code>', '2.3', 'group', +1, 'frac%'),
    ('flag_smurfgaps', '<code>smurfgaps</code>', '2.3', 'group', +1, 'frac%'),
    ('flag_glitches', '<code>glitches</code>', '2.3', 'group', +1, 'frac%'),
    ('obs_eff_curve1', 'Observing efficiency: all CMB obs', '2.4', 'wiki', -1, '%'),
    ('obs_eff_curve2', '… + PWV &lt; 2, N_dets &gt; 10', '2.4', 'wiki', -1, '%'),
    ('obs_eff_curve3', '… + excluding flagged samples', '2.4', 'wiki', -1, '%'),
    ('preproc_eff', 'Preprocessing efficiency (all groups)', '2.4', 'group', -1, 'frac%'),
    ('preproc_eff_arch', '… archived groups only', '2.4', 'group', -1, 'frac%'),
    ('loading_obs', 'Loading × observing', '2.4', 'cal', -1, 'frac%'),
    ('retention', 'Data retention (det-hours retained / acquired)', '2.4', 'group', -1, 'frac%'),
    ('det_hours_acq', 'Detector-hours acquired / week', '2.4', 'cal', -1, 'k'),
    ('det_hours_ret', 'Detector-hours retained / week', '2.4', 'cal', -1, 'k'),
    ('net_dry', 'Per-detector NET, dry obs (PWV &lt; 2 mm) [µK√s]', '3', 'dry', +1, 'f1'),
    ('yield_dry', 'Detector yield, dry obs (PWV &lt; 2 mm)', '3', 'dry', -1, 'frac%'),
    ('wn_Q', 'White noise Q (stats DB, ×10⁻⁶)', '3', 'group', +1, 'e6'),
    ('wn_T', 'White noise T (stats DB, ×10⁻⁶)', '3', 'group', +1, 'e6'),
    ('fknee_Q', 'f_knee Q [mHz]', '3', 'group', +1, 'mhz'),
    ('pwv', 'APEX PWV during CMB obs [mm]', '5', 'obs', 0, 'f2'),
]
MLAB = {k: l for k, l, *_ in M}
MDIR = {k: d for k, _, _, _, d, _ in M}
MUNIT = {k: u for k, *_, u in M}
MSRC = {k: s for k, _, _, s, _, _ in M}
DRY_PWV = S.DRY_PWV               # mm: the wiki's PWV cut
DRY_MIN_OBS = 3                    # dry observations needed for a dry-obs median

SECTIONS = [('1.1', 'Dataset coverage'), ('1.2', 'Top-level statistics'), ('2.1', 'Attrition'),
            ('2.1a', 'Why groups never reached the archive (share of expected groups)'),
            ('2.1b', 'The PWV and detector-count filter'), ('2.2', 'Detector-level cuts (fraction of 860 per wafer)'),
            ('2.2a', 'Cut steps'), ('2.3', 'Sample flags'), ('2.4', 'Efficiency and retention'),
            ('3', 'Noise'), ('5', 'Weather')]
NO_PWV = {'obs_count', 'obs_hours', 'duty', 'start_frac', 'lost_no_metadata', 'lost_crash', 'lost_not_attempted',
          'filt_pwv', 'flag_turnaround', 'flag_smurfgaps', 'pwv', 'det_hours_acq', 'loading_obs'}


def fmt(k, v):
    if v is None or not np.isfinite(v):
        return '–'
    u = MUNIT.get(k, 'f2')
    if u == 'frac%':
        return f'{100 * v:.1f}%' if abs(v) >= 0.001 or v == 0 else f'{100 * v:.2f}%'
    if u == '%':
        return f'{v:.1f}%'
    if u == 'n':
        return f'{v:.0f}'
    if u == 'h':
        return f'{v:.0f}'
    if u == 'k':
        return f'{v / 1000:.0f}k'
    if u == 'e6':
        return f'{v * 1e6:.1f}'
    if u == 'mhz':
        return f'{v * 1e3:.0f}'
    if u == 'f1':
        return f'{v:.1f}'
    return f'{v:.2f}'


# ------------------------------------------------------------------ evaluating a window

class Platform:
    def __init__(self, p, data):
        self.p, self.st, self.od, self.wiki = p, data['st'], data['od'], data['wiki']
        self.base_start = ts(S.PLATFORMS[p]['base_start']) if S.PLATFORMS[p]['base_start'] else self.st['t'].min()
        self.A, self.T, self.PW, self.G = {}, {}, {}, {}
        for b in BANDS[p]:
            g = self.st[self.st['band'] == b].reset_index(drop=True)
            self.G[b] = g
            self.A[b] = group_arrays(g)
            self.A[b]['yield_g'] = self.A[b]['yield']
            self.T[b] = g['t'].to_numpy()
            self.PW[b] = g['pwv'].to_numpy()
        self.ot = self.od['t'].to_numpy()
        self.odur = np.nan_to_num(self.od['duration'].to_numpy(dtype=float))
        self.opwv = self.od['pwv'].to_numpy()

    # group-pooled value over [a, b)
    def gval(self, b, k, a0, a1, mu=None):
        v, w = self.A[b][k]
        i0, i1 = np.searchsorted(self.T[b], [a0, a1])
        W = w[i0:i1].sum()
        if W <= 0:
            return np.nan, np.nan, 0
        val = (w[i0:i1] * v[i0:i1]).sum() / W
        exp = (w[i0:i1] * mu[i0:i1]).sum() / W if mu is not None else np.nan
        return S.out_value(k, val), (S.out_value(k, exp) if mu is not None else np.nan), int((w[i0:i1] > 0).sum())

    def cval(self, b, k, a0, a1):
        g = self.G[b]
        i0, i1 = np.searchsorted(self.T[b], [a0, a1])
        col, div = CAL[k]
        s = np.nansum(g[col].to_numpy()[i0:i1])
        if div is None:
            return s / (NDES * (a1 - a0))
        return s / div / ((a1 - a0) / WEEK)

    def oval(self, k, a0, a1):
        i0, i1 = np.searchsorted(self.ot, [a0, a1])
        if k == 'obs_count':
            return (i1 - i0) / ((a1 - a0) / WEEK)
        if k == 'obs_hours':
            return self.odur[i0:i1].sum() / 3600 / ((a1 - a0) / WEEK)
        if k == 'duty':
            return 100 * self.odur[i0:i1].sum() / (a1 - a0)
        if k == 'pwv':
            x = self.opwv[i0:i1]
            return float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan

    def wseries(self, b, k):
        if not self.wiki:
            return None
        s = self.wiki['bands'].get(b, {}).get(k if not k.startswith('obs_eff') else k)
        if not s:
            return None
        return np.asarray(s['week'], float), np.asarray(s['val'], float)

    def wval(self, b, k, a0, a1):
        s = self.wseries(b, k)
        if s is None:
            return np.nan
        w, v = s
        sel = (w >= a0 - 12 * 3600) & (w < a1 - 12 * 3600) & np.isfinite(v)
        return float(np.mean(v[sel])) if sel.any() else np.nan

    def pwv_at(self, t):
        """APEX PWV of the observations starting at times t (matched to the obsdb on the integer second)."""
        if not hasattr(self, '_pw_of'):
            self._pw_of = dict(zip(self.od['t'].round().astype(int), self.od['pwv']))
        return np.array([self._pw_of.get(int(round(x)), np.nan) for x in np.asarray(t, float)])

    def dval(self, b, k, a0, a1):
        """Median per-observation wiki value (net or yield) over the dry observations (PWV < 2 mm) in [a0, a1)."""
        if not self.wiki:
            return np.nan, 0
        cache = self.__dict__.setdefault('_dry', {})
        if (b, k) not in cache:
            s = self.wiki['bands'].get(b, {}).get(k[:-4])
            if not s or 'obs_t' not in s:
                cache[(b, k)] = None
            else:
                t, v = np.asarray(s['obs_t'], float), np.asarray(s['obs'], float)
                o = np.argsort(t)
                t, v = t[o], v[o]
                keep = (self.pwv_at(t) < DRY_PWV) & np.isfinite(v)
                cache[(b, k)] = (t[keep], v[keep])
        if cache[(b, k)] is None:
            return np.nan, 0
        t, v = cache[(b, k)]
        i0, i1 = np.searchsorted(t, [a0, a1])
        n = int(i1 - i0)
        return (float(np.median(v[i0:i1])) if n >= DRY_MIN_OBS else np.nan), n

    def target_check(self, b, k, v):
        """Pass/fail of a dry-observation value against the wiki baseline and goal."""
        if not np.isfinite(v):
            return None
        tg = (0.7, 0.8) if k == 'yield_dry' else tuple((self.wiki or {}).get('bands', {}).get(b, {}).get('targets', {}).get('net', (None, None)))
        if not tg or tg[0] is None:
            return None
        better = (lambda x, y: x <= y) if k == 'net_dry' else (lambda x, y: x >= y)
        if better(v, tg[1]):
            return dict(word='goal met', cls='pass', baseline=tg[0], goal=tg[1])
        if better(v, tg[0]):
            return dict(word='baseline met', cls='pass', baseline=tg[0], goal=tg[1])
        return dict(word='misses baseline', cls='fail', baseline=tg[0], goal=tg[1])

    def week_pwv(self, a0, a1):
        return self.oval('pwv', a0, a1)

    def evaluate(self, a0, a1):
        """{band: {metric: entry}} for the window [a0, a1)."""
        L = a1 - a0
        starts = np.arange(self.base_start, a0 - L + 1, WEEK)
        out = {}
        all_starts = starts
        for b in BANDS[self.p]:
            e = {}
            n_int = int(((self.T[b] >= a0) & (self.T[b] < a1)).sum())
            base = (self.T[b] >= self.base_start) & (self.T[b] < a0)
            # usual range only from windows with a normal amount of data: downtime windows
            # (a few groups, or none) would otherwise stretch it to zero
            cnt = np.searchsorted(self.T[b], all_starts + L) - np.searchsorted(self.T[b], all_starts)
            ref = np.median(cnt[cnt > 0]) if (cnt > 0).any() else 0
            starts = all_starts[cnt >= max(20, MIN_DATA_FRAC * ref)]
            for k, *_ in M:
                src = MSRC[k]
                if src == 'group':
                    v, w = self.A[b][k]
                    adj = k not in NO_PWV
                    mu = S.pwv_expectation(v, w, self.PW[b], base) if adj else None
                    rv, rexp, n = self.gval(b, k, a0, a1, mu)
                    hist, res = [], []
                    for s0 in starts:
                        hv, hexp, hn = self.gval(b, k, s0, s0 + L, mu)
                        if hn >= 20:
                            hist.append(hv)
                            res.append((np.log(hv) - np.log(hexp)) if (k in S.LOG_METRICS and hv > 0 and hexp > 0) else hv - hexp)
                    rres = (np.log(rv) - np.log(rexp)) if (k in S.LOG_METRICS and rv > 0 and rexp > 0) else rv - rexp
                    e[k] = entry(k, rv, hist, rexp if adj else np.nan, res if adj else None, rres, n)
                elif src == 'cal':
                    rv = self.cval(b, k, a0, a1)
                    e[k] = entry(k, rv, [self.cval(b, k, s0, s0 + L) for s0 in starts], np.nan, None, np.nan, n_int)
                elif src == 'dry':
                    rv, n = self.dval(b, k, a0, a1)
                    e[k] = entry(k, rv, [self.dval(b, k, s0, s0 + L)[0] for s0 in starts], np.nan, None, np.nan, n)
                    tc = self.target_check(b, k, rv)
                    if tc:
                        e[k]['target'] = tc
                elif src == 'obs':
                    rv = self.oval(k, a0, a1)
                    e[k] = entry(k, rv, [self.oval(k, s0, s0 + L) for s0 in starts], np.nan, None, np.nan, None if k in ('obs_count', 'obs_hours', 'duty') else n_int)
                else:  # wiki weekly series: mean of the weeks in the window; PWV via a linear fit over weeks
                    rv = self.wval(b, k, a0, a1)
                    hist = [self.wval(b, k, s0, s0 + L) for s0 in starts]
                    exp, res, rres = np.nan, None, np.nan
                    if k not in NO_PWV and k.startswith(('yield', 'map_eff', 'net', 'array_net', 'depth')):
                        hp = np.array([self.week_pwv(s0, s0 + L) for s0 in starts])
                        hv = np.array(hist)
                        ok = np.isfinite(hp) & np.isfinite(hv)
                        if ok.sum() >= 8:
                            c = np.polyfit(hp[ok], hv[ok], 1)
                            rp = self.week_pwv(a0, a1)
                            exp = float(np.polyval(c, rp)) if np.isfinite(rp) else np.nan
                            res = list(hv[ok] - np.polyval(c, hp[ok]))
                            rres = rv - exp
                    e[k] = entry(k, rv, hist, exp, res, rres, n_int)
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
        sd = max(1.4826 * np.median(np.abs(r - md)), S.floor_of(k if k in S.LOG_METRICS else 'x'))
        e['z_adj'] = float((rres - md) / sd)
    e['status'] = status(k, e)
    return e


def status(k, e):
    """normal / weather / worse / better / watch. Display uses the 25–75% range; the call needs a 3-sigma
    departure (robust sigma = IQR / 1.35, with a floor), so an ordinary week rarely shows "worse"."""
    d = MDIR.get(k, 0)
    v = e.get('value')
    if not d or 'p25' not in e or v is None or not np.isfinite(v):
        return 'info'
    floor = S.floor_of(k) if MUNIT.get(k) == 'frac%' else max(0.02 * abs(e['med']), 1e-12)
    sd = max((e['p75'] - e['p25']) / 1.349, floor)
    z = d * (v - e['med']) / sd
    za = e.get('z_adj')
    za = d * za if za is not None and np.isfinite(za) else None
    few = (e['n'] or 999) < (DRY_MIN_OBS * 3 if MSRC.get(k) == 'dry' else S.MIN_GROUPS_ANOM)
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


# ------------------------------------------------------------------ inline SVG range bars

STATUS = {'normal': ('#1a7f37', 'normal'), 'weather': ('#2166ac', 'weather'), 'worse': ('#b2182b', 'worse'),
          'better': ('#1a7f37', 'better'), 'watch': ('#b35806', 'watch'), 'info': ('#5E6C84', '')}


def bar(k, e):
    """Range bar: box = 25–75% of past windows, whiskers = 10–90%, tick = median, ◇ = expected at this PWV, ● = this interval."""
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
        tag += (f' <span class="st st-{tc["cls"]}" title="wiki baseline {fmt(k, tc["baseline"])}, goal {fmt(k, tc["goal"])}">'
                f'{tc["word"]}</span>')
    return dict(value=fmt(k, e.get('value')), usual=usual, exp=exp, bar=bar(k, e) if show_bar else '', tag=tag, status=st)


# ------------------------------------------------------------------ figures (plotly JSON)

def ptime(t):
    return pd.to_datetime(np.asarray(t, float), unit='s', utc=True).strftime('%Y-%m-%d %H:%M').tolist()


def bounded(x, y, lo, hi, name, color, hover_unit, **kw):
    """In-range points plus ▲/▼ markers at the axis edge for values outside [lo, hi]."""
    x, y = np.asarray(x), np.asarray(y, float)
    inr = (y >= lo) & (y <= hi)
    tr = [dict(type='scatter', mode=kw.get('mode', 'markers'), x=list(x[inr]), y=[round(v, 3) for v in y[inr]], name=name,
               marker=dict(color=color, size=kw.get('size', 4)), line=dict(color=color, width=1),
               hovertemplate=f'%{{x}}<br>%{{y:.2f}} {hover_unit}<extra>{name}</extra>')]
    for sel, edge, sym, word in [(y > hi, hi, 'triangle-up', 'above'), (y < lo, lo, 'triangle-down', 'below')]:
        if sel.any():
            tr.append(dict(type='scatter', mode='markers', x=list(x[sel]), y=[edge] * int(sel.sum()), name=f'{name} ({word} axis)',
                           marker=dict(color=color, size=8, symbol=sym), customdata=[round(v, 2) for v in y[sel]],
                           hovertemplate=f'%{{x}}<br>%{{customdata}} {hover_unit} ({word} the axis range)<extra>{name}</extra>',
                           showlegend=False))
    return tr


def fig_pwv(pl, a0, a1):
    t, p = S.load_pwv(a0 - 3 * DAY, a1)
    sel = (t >= a0) & (t < a1)
    t, p = t[sel], p[sel]
    if len(t) > 6000:
        k = len(t) // 6000 + 1
        t, p = t[::k], p[::k]
    tr = bounded(ptime(t), p, 0, PWV_MAX, 'APEX PWV', '#17becf', 'mm', mode='markers', size=3)
    i0, i1 = np.searchsorted(pl.ot, [a0, a1])
    shapes = [dict(type='rect', xref='x', yref='paper', x0=ptime([s])[0], x1=ptime([s + d])[0], y0=0, y1=0.06,
                   fillcolor='rgba(46,125,50,0.6)', line=dict(width=0)) for s, d in zip(pl.ot[i0:i1], pl.odur[i0:i1])]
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


def sunday(t):
    t = np.asarray(t, float)
    d = np.floor(t / DAY)
    return (d - (d + 4) % 7) * DAY                     # 1970-01-04 was a Sunday


def scale_of(k):
    u = MUNIT[k]
    return 100.0 if u == 'frac%' else (1e6 if u == 'e6' else (1e3 if u == 'mhz' else (1e-3 if u == 'k' else 1.0)))


def _day(z):
    return np.floor(np.asarray(z, float) / DAY) * DAY + DAY / 2


def agg(pl, b, k, a_from, a1):
    """(per-obs t, v), (daily t, v), (weekly t, v) for metric k over [a_from, a1); weekly bins start on Sundays."""
    src = MSRC[k]
    empty = (np.array([]), np.array([]))

    def pooled(t, wv, w, keyf):
        df = pd.DataFrame({'k': keyf(t), 'wv': wv, 'w': w})
        g = df.groupby('k')[['wv', 'w']].sum()
        g = g[g['w'] > 0]
        return g.index.to_numpy(float), np.array([S.out_value(k, x) for x in (g['wv'] / g['w']).to_numpy()])

    if src == 'group':
        v, w = pl.A[b][k]
        i0, i1 = np.searchsorted(pl.T[b], [a_from, a1])
        t, vv, ww = pl.T[b][i0:i1], v[i0:i1], w[i0:i1]
        ok = ww > 0
        t, vv, ww = t[ok], vv[ok], ww[ok]
        if not len(t):
            return empty, empty, empty
        # one point per observation (all of its wafers pooled), then per day and per week
        return pooled(t, vv * ww, ww, lambda x: x), pooled(t, vv * ww, ww, _day), pooled(t, vv * ww, ww, sunday)
    if src == 'wiki':
        s = pl.wiki['bands'].get(b, {}).get(k) if pl.wiki else None
        if not s:
            return empty, empty, empty
        wk_t, wk_v = np.asarray(s['week'], float), np.asarray(s['val'], float)
        sel = (wk_t >= a_from - DAY) & (wk_t < a1)
        weekly = (sunday(wk_t[sel] + DAY / 2), wk_v[sel])
        if 'obs_t' not in s:
            return empty, empty, weekly
        ot, ov = np.asarray(s['obs_t'], float), np.asarray(s['obs'], float)
        sel = (ot >= a_from) & (ot < a1) & np.isfinite(ov)
        ot, ov = ot[sel], ov[sel]
        df = pd.DataFrame({'d': _day(ot), 'v': ov}).groupby('d')['v'].median()
        return (ot, ov), (df.index.to_numpy(float), df.to_numpy()), weekly
    if src == 'cal':
        g = pl.G[b]
        i0, i1 = np.searchsorted(pl.T[b], [a_from, a1])
        col, div = CAL[k]
        t, x = pl.T[b][i0:i1], np.nan_to_num(g[col].to_numpy()[i0:i1])

        def per_time(keyf, span):
            df = pd.DataFrame({'k': keyf(t), 'x': x}).groupby('k')['x'].sum()
            vals = df.to_numpy() / (NDES * span) if div is None else df.to_numpy() / div / (span / WEEK)
            return df.index.to_numpy(float), vals
        return empty, per_time(_day, DAY), per_time(sunday, WEEK)
    # obsdb metrics
    i0, i1 = np.searchsorted(pl.ot, [a_from, a1])
    t, dur, pw = pl.ot[i0:i1], pl.odur[i0:i1], pl.opwv[i0:i1]
    if k == 'pwv':
        def med(keyf):
            d = pd.DataFrame({'k': keyf(t), 'v': pw}).groupby('k')['v'].median()
            return d.index.to_numpy(float), d.to_numpy()
        return (t, pw), med(_day), med(sunday)

    def per_time(keyf, span):
        df = pd.DataFrame({'k': keyf(t), 'n': 1.0, 'h': dur}).groupby('k')[['n', 'h']].sum()
        if k == 'obs_count':
            vals = df['n'].to_numpy() * WEEK / span
        elif k == 'obs_hours':
            vals = df['h'].to_numpy() / 3600 * WEEK / span
        else:
            vals = 100 * df['h'].to_numpy() / span
        return df.index.to_numpy(float), vals
    return empty, per_time(_day, DAY), per_time(sunday, WEEK)


def ytitle(k):
    """Axis title with its unit: fractions are plotted in percent."""
    lab = re.sub('<[^>]+>', '', MLAB[k]).replace('&lt;', '<').replace('&gt;', '>')
    u = MUNIT.get(k)
    if u in ('frac%', '%') and '%' not in lab:
        return f'{lab} [%]'
    if u == 'k':
        return f'{lab} [det-h]'
    return lab


def robust_range(core, extra):
    """y-range from the bulk of the data: 2–98% of `core` (per-observation, or daily when there are none),
    held within median ± 5 IQR so a tail of near-empty observations (array NET of an obs with a handful of
    detectors) cannot squash the plot; `extra` values (typical band, weekly points) widen it only when they
    are within two ranges of it. Anything outside is drawn as ▲/▼ at the edge."""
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
    """A lines+markers trace with out-of-range points removed from the line and drawn as ▲/▼ at the edge."""
    y = np.asarray(y, float)
    keep = np.isfinite(y) & (y >= lo) & (y <= hi)
    tr = [dict(base, x=list(x), y=[round(float(v), 4) if k_ else None for v, k_ in zip(y, keep)])]
    for sel, edge, sym, word in [(np.isfinite(y) & (y > hi), hi, 'triangle-up', 'above'), (np.isfinite(y) & (y < lo), lo, 'triangle-down', 'below')]:
        if sel.any():
            tr.append(dict(type='scatter', mode='markers', x=[xx for xx, s in zip(x, sel) if s], y=[edge] * int(sel.sum()),
                           marker=dict(color=base['line']['color'], size=9, symbol=sym), customdata=[round(float(v), 3) for v in y[sel]],
                           hovertemplate=f'%{{x}}: %{{customdata}} ({word} the axis range)<extra>{base["name"]}</extra>',
                           legendgroup=base.get('legendgroup'), showlegend=False))
    return tr


def fig_trend(pls, keys, a0, a1, title_unit, cad):
    """Focused time series: per-observation points, daily and weekly values over the interval and the 8 weeks
    (weekly report) or 6 months (monthly report) before it, against the typical week (shaded: 25–75% of the
    weekly values since the baseline start, low-data weeks excluded; dashed: their median). The y-range follows
    the bulk of the data (robust_range); outliers sit at the edge as ▲/▼."""
    x0 = a0 - (8 * WEEK if cad == 'weekly' else 182 * DAY)
    combined = len(pls) > 1
    per = [(p, pl, j, b) for p, pl in pls.items() for j, b in enumerate(BANDS[p])]
    traces, buttons, layout_by, spans = [], [], {}, []
    for i, k in enumerate(keys):
        sc = scale_of(k)
        first = len(traces)
        shapes = [dict(type='rect', xref='x', yref='paper', x0=ptime([a0])[0], x1=ptime([a1])[0], y0=0, y1=1,
                       fillcolor='rgba(255,215,0,0.22)', line=dict(width=0), layer='below')]
        series, core, extra = [], [], []
        for p, pl, j, b in per:
            if MSRC[k] == 'obs' and j > 0:
                continue                                   # obsdb quantities are the same for both bands
            c = S.PLATFORMS[p]['color'] if combined else ['#1f77b4', '#d62728'][j]
            nm = (f'{p} {b}' if combined else b) if MSRC[k] != 'obs' else (p if combined else 'all obs')
            (pt, pv), (dt_, dv), (wt, wv) = agg(pl, b, k, x0, a1)
            (_, _), (_, _), (bt, bv) = agg(pl, b, k, pl.base_start, a0)
            if MSRC[k] in ('group', 'cal') and len(bt):
                cnt = np.searchsorted(pl.T[b], bt + WEEK) - np.searchsorted(pl.T[b], bt)
                bv = bv[cnt >= max(20, MIN_DATA_FRAC * np.median(cnt))]
            elif MSRC[k] == 'obs' and len(bt):
                cnt = np.searchsorted(pl.ot, bt + WEEK) - np.searchsorted(pl.ot, bt)
                bv = bv[cnt >= max(3, MIN_DATA_FRAC * np.median(cnt))]
            bv = bv[np.isfinite(bv)] if len(bv) else bv
            pv, dv, wv = (np.asarray(x, float) * sc for x in (pv, dv, wv))
            show_obs = len(pt) and not combined
            core += list(pv if show_obs else dv)
            extra += list(wv)
            if len(bv) >= 5 and not combined:
                q25, q50, q75 = np.quantile(bv, [0.25, 0.5, 0.75]) * sc
                shapes.append(dict(type='rect', xref='paper', yref='y', x0=0, x1=1, y0=q25, y1=q75,
                                   fillcolor=c, opacity=0.10, line=dict(width=0), layer='below'))
                shapes.append(dict(type='line', xref='paper', yref='y', x0=0, x1=1, y0=q50, y1=q50,
                                   line=dict(color=c, width=1, dash='dash')))
                extra += [q25, q75]
            if pl.wiki and k in ('yield', 'map_eff', 'net', 'array_net', 'depth') and not combined:
                tg = {'yield': (0.7, 0.8), 'map_eff': (14, 16)}.get(k) or tuple(pl.wiki['bands'].get(b, {}).get('targets', {}).get(k, (None, None)))
                if tg and tg[0]:
                    for val, dash in [(tg[0], 'dot'), (tg[1], 'dashdot')]:
                        shapes.append(dict(type='line', xref='paper', yref='y', x0=0, x1=1, y0=val * sc, y1=val * sc,
                                           line=dict(color='#5E6C84', dash=dash, width=1)))
            series.append((nm, c, j, show_obs, pt, pv, dt_, dv, wt, wv))
        yr = robust_range(core, extra)
        if yr and MUNIT.get(k) in ('frac%', '%'):
            yr = [max(yr[0], -2.0), min(yr[1], 102.0)]
        lo, hi = yr if yr else (-np.inf, np.inf)
        for nm, c, j, show_obs, pt, pv, dt_, dv, wt, wv in series:
            if show_obs:
                for t_ in bounded(ptime(pt), pv, lo, hi, f'{nm} per obs', c, '', size=3):
                    t_['marker']['opacity'] = 0.35
                    t_['legendgroup'] = nm
                    traces.append(t_)
            if len(dt_):
                traces += clipped_line(ptime(dt_), dv, lo, hi, dict(
                    type='scatter', mode='lines+markers', name=f'{nm} daily', legendgroup=nm, marker=dict(size=4),
                    line=dict(color=c, width=1, dash=DASH[j] if combined else 'solid'),
                    hovertemplate=f'%{{x|%Y-%m-%d}}: %{{y:.3g}}<extra>{nm} daily</extra>'))
            if len(wt):
                traces += clipped_line(ptime(wt + 3.5 * DAY), wv, lo, hi, dict(
                    type='scatter', mode='lines+markers', name=f'{nm} weekly', legendgroup=nm, marker=dict(size=9, symbol='square'),
                    line=dict(color=c, width=3, dash=DASH[j] if combined else 'solid'),
                    hovertemplate=f'week of %{{x|%Y-%m-%d}}: %{{y:.3g}}<extra>{nm} weekly</extra>'))
        spans.append((first, len(traces)))
        layout_by[k] = dict(shapes=shapes, yr=yr)
    for i, k in enumerate(keys):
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
    k0 = keys[0]
    lay = dict(height=440, margin=dict(l=70, r=20, t=70, b=40), plot_bgcolor='white', shapes=layout_by[k0]['shapes'],
               xaxis=dict(gridcolor='#eee', range=[ptime([x0])[0], ptime([a1 + DAY])[0]], type='date'),
               yaxis=dict(gridcolor='#eee', title=ytitle(k0)),
               updatemenus=[dict(buttons=buttons, direction='down', x=0, xanchor='left', y=1.2, yanchor='top')],
               legend=dict(orientation='h', x=1, xanchor='right', y=1.2, font=dict(size=10)))
    if layout_by[k0]['yr']:
        lay['yaxis']['range'] = layout_by[k0]['yr']
    return dict(data=traces, layout=lay)


PWV_BINS = [0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]


def fig_obs_vs_pwv(pl, a0, a1, key, unit, ylo=None, yhi=None):
    """Per-observation wiki quantity vs PWV: the baseline as median and 25–75% band per PWV bin, this interval as points."""
    if not pl.wiki:
        return None
    traces, shapes, core, extra = [], [], [], []
    sc = 100.0 if key == 'yield' else 1.0
    data = []
    for j, b in enumerate(BANDS[pl.p]):
        s = pl.wiki['bands'].get(b, {}).get(key)
        if not s or 'obs_t' not in s:
            continue
        t, v = np.asarray(s['obs_t'], float), np.asarray(s['obs'], float) * sc
        pw = pl.pwv_at(t)
        h = (t >= pl.base_start) & (t < a0) & np.isfinite(pw) & np.isfinite(v)
        r = (t >= a0) & (t < a1) & np.isfinite(pw) & np.isfinite(v)
        data.append((j, b, pw, v, h, r))
        core += list(v[h])
        tg = (0.7, 0.8) if key == 'yield' else tuple(pl.wiki['bands'].get(b, {}).get('targets', {}).get(key, (None, None)))
        if tg and tg[0]:
            for val, dash, word in [(tg[0], 'dot', 'baseline'), (tg[1], 'dashdot', 'goal')]:
                shapes.append(dict(type='line', xref='paper', yref='y', x0=0, x1=1, y0=val * sc, y1=val * sc,
                                   line=dict(color=['#1f77b4', '#d62728'][j], dash=dash, width=1)))
                extra.append(val * sc)
    yr = [ylo, yhi] if ylo is not None and yhi is not None else robust_range(core, extra)
    if yr is None:
        return None
    lo, hi = yr
    mids = [(a + b_) / 2 for a, b_ in zip(PWV_BINS[:-1], PWV_BINS[1:])] + [PWV_MAX + 0.15]
    for j, b, pw, v, h, r in data:
        c = ['#1f77b4', '#d62728'][j]
        rgb = ','.join(str(int(c[i:i + 2], 16)) for i in (1, 3, 5))
        idx = np.digitize(np.minimum(pw, PWV_MAX + 0.1), PWV_BINS[1:])       # 0..len(bins)-1, last = ≥ 4 mm
        med, q25, q75, xs = [], [], [], []
        for m in range(len(mids)):
            vv = v[h & (idx == m)]
            if len(vv) >= 10:
                a_, b2, c_ = np.quantile(vv, [0.25, 0.5, 0.75])
                xs.append(mids[m]); q25.append(a_); med.append(b2); q75.append(c_)
        if xs:
            traces.append(dict(type='scatter', mode='lines', x=xs + xs[::-1], y=list(np.clip(q75, lo, hi)) + list(np.clip(q25, lo, hi))[::-1],
                               fill='toself', fillcolor=f'rgba({rgb},0.15)', line=dict(width=0), name=f'{b} baseline 25–75%',
                               legendgroup=b, hoverinfo='skip'))
            traces.append(dict(type='scatter', mode='lines+markers', x=xs, y=[round(float(x), 3) for x in med], name=f'{b} baseline median',
                               line=dict(color=c, width=2), marker=dict(size=5), legendgroup=b,
                               hovertemplate=f'PWV %{{x:.2f}} mm: median %{{y:.3g}}<extra>{b} baseline</extra>'))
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


def fig_hist(pl, a0, a1, key, unit):
    if not pl.wiki:
        return None
    traces = []
    for j, b in enumerate(BANDS[pl.p]):
        s = pl.wiki['bands'].get(b, {}).get(key)
        if not s or 'obs_t' not in s:
            continue
        t = np.asarray(s['obs_t'], float)
        v = np.asarray(s['obs'], float)
        c = ['#1f77b4', '#d62728'][j]
        h = v[(t >= pl.base_start) & (t < a0) & np.isfinite(v)]
        r = v[(t >= a0) & (t < a1) & np.isfinite(v)]
        if len(h) < 20:
            continue
        lo, hi = np.quantile(h, [0.005, 0.995])
        bins = dict(start=float(lo), end=float(hi), size=float((hi - lo) / 40))
        traces.append(dict(type='histogram', x=list(np.clip(h, lo, hi)), histnorm='probability density', xbins=bins, name=f'{b} history',
                           marker=dict(color=c), opacity=0.25))
        if len(r):
            traces.append(dict(type='histogram', x=list(np.clip(r, lo, hi)), histnorm='probability density', xbins=bins, name=f'{b} this interval',
                               marker=dict(color='rgba(0,0,0,0)', line=dict(color=c, width=2))))
    return dict(data=traces, layout=dict(barmode='overlay', height=330, margin=dict(l=60, r=20, t=30, b=50), plot_bgcolor='white',
                                         xaxis=dict(title=f'{unit} (values beyond the 0.5–99.5% range piled at the edges)', gridcolor='#eee'),
                                         yaxis=dict(title='density', gridcolor='#eee'), legend=dict(orientation='h', y=1.12)))


def fig_daily(pl, a0, a1):
    g = pl.st[(pl.st['t'] >= a0) & (pl.st['t'] < a1)].copy()
    if g.empty:
        return None
    g['day'] = pd.to_datetime(g['t'], unit='s', utc=True).dt.floor('D').dt.strftime('%Y-%m-%d')
    g['cat'] = np.where(g['archived'] > 0, 'in proc archive', np.where(g['in_init'] > 0, 'lost init → proc',
                        np.where(g['loss'].isin(list(S.LOSS_STEP) + ['other_step']), 'lost: all dets cut', 'lost: ' + g['loss'].str.replace('_', ' '))))
    tab = g.groupby(['day', 'cat']).size().unstack(fill_value=0)
    col = {'in proc archive': '#2ca02c', 'lost init → proc': '#98df8a', 'lost: all dets cut': '#ff7f0e',
           'lost: no metadata': '#d62728', 'lost: crash': '#7f7f7f', 'lost: not attempted': '#bcbd22'}
    tr = [dict(type='bar', x=list(tab.index), y=tab[c].tolist(), name=c, marker=dict(color=col.get(c, '#999')),
               hovertemplate=f'%{{x}}: %{{y}} groups<extra>{c}</extra>') for c in col if c in tab]
    return dict(data=tr, layout=dict(barmode='stack', height=300, margin=dict(l=60, r=20, t=30, b=40), plot_bgcolor='white',
                                     xaxis=dict(range=[iso(a0), iso(a1)], type='date'), yaxis=dict(title='groups per day', gridcolor='#eee'),
                                     legend=dict(orientation='h', y=1.15)))


def fig_presence(pl, a0, a1):
    o = pl.od[(pl.od['t'] >= a0 - 14 * DAY) & (pl.od['t'] < a1)].copy()
    if o.empty:
        return None
    o['day'] = pd.to_datetime(o['t'], unit='s', utc=True).dt.floor('D').dt.strftime('%Y-%m-%d')
    days = sorted(o['day'].unique())
    wl = [f'ws{k}' for k in range(7)]
    z, tx = [], []
    for w in wl:
        has = o['wafer_slots_list'].fillna('').str.contains(w)
        fr = has.groupby(o['day']).mean()
        n = o.groupby('day').size()
        z.append([round(100 * fr.get(d, np.nan), 1) for d in days])
        tx.append([f'{w} {d}: in {int(round(fr.get(d, 0) * n.get(d, 0)))} of {n.get(d, 0)} CMB obs' for d in days])
    x0 = next((d for d in days if d >= iso(a0)), days[0])
    return dict(data=[dict(type='heatmap', z=z, x=days, y=wl, customdata=tx, hovertemplate='%{customdata}<extra></extra>',
                           colorscale=[[0, '#d62728'], [0.5, '#fdd49e'], [1, '#2ca02c']], zmin=0, zmax=100, xgap=1, ygap=1,
                           colorbar=dict(title=dict(text='% of the day\'s CMB obs', side='right'), thickness=10))],
                layout=dict(height=300, margin=dict(l=70, r=20, t=40, b=50), plot_bgcolor='white',
                            title=dict(text='Wafer presence: % of each day\'s CMB observations that include the wafer', font=dict(size=13), x=0.01),
                            xaxis=dict(title='day (UTC)'), yaxis=dict(title='wafer slot'),
                            shapes=[dict(type='rect', xref='x', yref='paper', x0=x0, x1=days[-1], y0=-0.02, y1=1.02,
                                         line=dict(color='black', width=2), fillcolor='rgba(0,0,0,0)')]))


def fig_monthly_bars(pl, a0, a1):
    """Monthly detector-hours acquired (light) and retained (solid), and retention in its own panel below."""
    g = pl.st[pl.st['t'] < a1].copy()
    g['mon'] = pd.to_datetime(g['t'], unit='s', utc=True).dt.strftime('%Y-%m')
    tr = []
    for j, b in enumerate(BANDS[pl.p]):
        gb = g[g['band'] == b]
        acq = gb.groupby('mon')['acq_s'].sum() / 3600
        ret = gb[gb['archived'] > 0].groupby('mon')['det_s_map'].sum() / 3600
        acq_a = gb[gb['archived'] > 0].groupby('mon')['acq_s'].sum() / 3600
        c = ['#1f77b4', '#d62728'][j]
        rgb = ','.join(str(int(c[i:i + 2], 16)) for i in (1, 3, 5))
        tr.append(dict(type='bar', x=list(acq.index), y=[round(v / 1e3, 1) for v in acq], name=f'{b} acquired',
                       marker=dict(color=f'rgba({rgb},0.30)', line=dict(color=c, width=1)), offsetgroup=f'{b}a',
                       hovertemplate=f'%{{x}}: %{{y}}k det-h acquired<extra>{b}</extra>'))
        tr.append(dict(type='bar', x=list(ret.index), y=[round(v / 1e3, 1) for v in ret], name=f'{b} retained',
                       marker=dict(color=c), offsetgroup=f'{b}r',
                       hovertemplate=f'%{{x}}: %{{y}}k det-h retained<extra>{b}</extra>'))
        rt = (ret / acq_a).reindex(acq.index)
        tr.append(dict(type='scatter', mode='lines+markers', x=list(rt.index), y=[None if not np.isfinite(v) else round(100 * v, 1) for v in rt],
                       name=f'{b} retention', yaxis='y2', line=dict(color=c, dash=DASH[j], width=2), marker=dict(size=6),
                       hovertemplate=f'%{{x}}: %{{y}}% of archived det-h retained<extra>{b}</extra>'))
    m0, m1 = iso(a0, '%Y-%m'), iso(a1 - 1, '%Y-%m')
    return dict(data=tr, layout=dict(
        barmode='group', height=480, margin=dict(l=70, r=20, t=30, b=40), plot_bgcolor='white',
        xaxis=dict(anchor='y2'),
        yaxis=dict(title='detector-hours [thousand]', gridcolor='#eee', domain=[0.40, 1.0]),
        yaxis2=dict(title='retention [%]', gridcolor='#eee', domain=[0.0, 0.30], range=[0, 100], anchor='x'),
        shapes=[dict(type='rect', xref='x', yref='paper', x0=m0, x1=m1, y0=0, y1=1, fillcolor='rgba(255,215,0,0.25)',
                     line=dict(width=0), layer='below')],
        legend=dict(orientation='h', y=1.12)))


# ------------------------------------------------------------------ headline

OBS_TIME_FAMILY = ['obs_count', 'obs_hours', 'duty', 'det_hours_acq', 'det_hours_ret', 'loading_obs', 'obs_eff_curve1',
                   'obs_eff_curve2', 'obs_eff_curve3']
FOLD_NOTE = {}


def headline(per, ev, wafer_notes, pwv):
    """Short summary: conditions, at most five things that need a look, at most three wafer notes, counts.
    Everything else goes in a collapsed details block."""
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
    first = next(iter(ev.values()))
    cond = []
    if pwv and 'med' in pwv:
        cond.append(f'PWV {fmt("pwv", pwv["value"])} mm (typical {fmt("pwv", pwv["p25"])}–{fmt("pwv", pwv["p75"])})')
    oc = first.get('obs_count', {})
    if 'med' in oc:
        cond.append(f'{fmt("obs_count", oc["value"])} CMB observations / week (typical {fmt("obs_count", oc["med"])})')
    L = ['<b>Conditions:</b> ' + '; '.join(cond) + '.'] if cond else []
    groups = {'worse': {}, 'weather': {}, 'better': {}, 'watch': {}}
    counts = {'normal': 0, 'worse': 0, 'weather': 0, 'better': 0, 'watch': 0}
    seen_obs = set()
    for col, e in ev.items():
        plat = col.split()[0] if ' ' in col else ''
        for k, x in e.items():
            if MDIR.get(k, 0) == 0 or not isinstance(x, dict) or x.get('status') not in counts:
                continue
            ccol = col
            if MSRC.get(k) == 'obs':                       # same for both bands: count once per platform
                if (plat, k) in seen_obs:
                    continue
                seen_obs.add((plat, k))
                ccol = plat or 'all bands'
            counts[x['status']] += 1
            if x['status'] in groups:
                groups[x['status']].setdefault(k, []).append((ccol, x))
    # less observing time drives hours, duty cycle, detector-hours and loading: report it once
    if 'obs_count' in groups['worse'] or 'obs_hours' in groups['worse']:
        folded = [k for k in OBS_TIME_FAMILY if k in groups['worse'] and k != 'obs_count']
        lead = 'obs_count' if 'obs_count' in groups['worse'] else 'obs_hours'
        folded = [k for k in folded if k != lead]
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
    if wafer_notes:
        L.append('<b>Wafers:</b> ' + ' '.join(wafer_notes[:3]) + (f' <small>(+{len(wafer_notes) - 3} more below)</small>' if len(wafer_notes) > 3 else ''))
    L.append(f'<small>{counts["normal"]} normal · {counts["weather"]} worse but expected for this PWV · {counts["better"]} better · '
             f'{counts["watch"]} on too few groups to judge · {counts["worse"]} worse</small>')
    det = []
    if len(worse) > 5:
        det.append('<b>More worse than usual:</b><ul>' + ''.join(f'<li>{line(k, groups["worse"][k])}</li>' for k in worse[5:]) + '</ul>')
    for st, title in (('weather', 'Worse, but as expected for this PWV'), ('watch', 'Outside the usual range on too few groups'),
                      ('better', 'Better than usual')):
        if groups[st]:
            det.append(f'<b>{title}:</b><ul>' + ''.join(f'<li>{line(k, v)}</li>' for k, v in groups[st].items()) + '</ul>')
    if len(wafer_notes) > 3:
        det.append('<b>More wafer notes:</b><ul>' + ''.join(f'<li>{w}</li>' for w in wafer_notes[3:]) + '</ul>')
    if det:
        L.append('<details><summary>Details</summary>' + ''.join(det) + '</details>')
    return L


def wafer_notes(pl, a0, a1):
    out = []
    L = a1 - a0
    starts = np.arange(pl.base_start, a0 - L + 1, WEEK)
    for k in range(7):
        w = f'ws{k}'
        pres = pl.od['wafer_slots_list'].fillna('').str.contains(w).to_numpy(dtype=float)
        val = lambda s0, s1: pres[np.searchsorted(pl.ot, s0):np.searchsorted(pl.ot, s1)].mean() if np.searchsorted(pl.ot, s1) > np.searchsorted(pl.ot, s0) else np.nan
        r = val(a0, a1)
        h = np.array([val(s0, s0 + L) for s0 in starts])
        h = h[np.isfinite(h)]
        if len(h) >= 5 and np.isfinite(r) and r < min(0.95, np.quantile(h, 0.05)):
            out.append(f'{w} in {100 * r:.0f}% of CMB observations (usually {100 * np.median(h):.0f}%).')
    for b in BANDS[pl.p]:
        g = pl.G[b]
        for wf in sorted(g['wafer'].unique(), key=lambda x: int(x[2:])):
            gi = np.where(g['wafer'].to_numpy() == wf)[0]
            tw = pl.T[b][gi]
            ri = (tw >= a0) & (tw < a1)
            if ri.sum() < 30:
                continue
            notes = []
            for k in ('archive_frac', 'lost_noise', 'cut_detcal_nan_cuts', 'cut_det_bias_flags', 'flag_total', 'wn_Q'):
                v, wt = pl.A[b][k]
                v, wt = v[gi], wt[gi]
                hw = (tw >= pl.base_start) & (tw < a0) & (wt > 0)
                if hw.sum() < 200:
                    continue
                rv = S.out_value(k, (v[ri] * wt[ri]).sum() / wt[ri].sum()) if wt[ri].sum() > 0 else np.nan
                hv = S.out_value(k, (v[hw] * wt[hw]).sum() / wt[hw].sum())
                band_r = pl.gval(b, k, a0, a1)[0]
                d = MDIR[k]
                if not np.isfinite(rv):
                    continue
                if k in S.LOG_METRICS:
                    big = d * (rv / hv - 1) >= 0.25 and d * (rv / band_r - 1) >= 0.15
                else:
                    big = d * (rv - hv) >= 0.05 and d * (rv - band_r) >= 0.03
                if big:
                    notes.append(f'{re.sub("<[^>]+>", "", MLAB[k])} {fmt(k, rv)} (its usual {fmt(k, hv)}; other wafers {fmt(k, band_r)})')
            if notes:
                out.append(f'{b} {wf}: ' + '; '.join(notes) + '.')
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
.head{border:1px solid var(--line);border-left:5px solid var(--accent);border-radius:6px;padding:8px 16px;margin:14px 0}
.head p{margin:6px 0}.head ul{margin:2px 0 6px 18px;padding:0}.note{color:var(--muted);font-size:12.5px}
.legend svg{vertical-align:middle}code{background:var(--soft);padding:0 4px;border-radius:3px}
.kv td:first-child{color:var(--muted)}small{color:var(--muted)}
"""

LEGEND = ('<p class="note legend">Range bar: <svg width="160" height="16"><line x1="20" y1="8" x2="112" y2="8" stroke="#8993A4" stroke-width="1.5"/>'
          '<rect x="40" y="4" width="50" height="8" rx="2" fill="#C1C7D0"/><line x1="62" y1="2" x2="62" y2="14" stroke="#42526E" stroke-width="2"/>'
          '<path d="M105 3 L110 8 L105 13 L100 8 Z" fill="none" stroke="#b2182b" stroke-width="1.5"/><circle cx="135" cy="8" r="4.5" fill="#b2182b"/></svg> '
          'box: typical (middle half, 25–75%) of earlier windows of the same length with a normal amount of data; whiskers: 10–90%; '
          'tick: median; ◇: expected at this interval\'s PWV; ●: this interval. Status: <span class="st st-worse">worse</span> at least 3 robust '
          'standard deviations (IQR / 1.35) on the bad side of the median and not explained by PWV; <span class="st st-weather">weather</span> '
          'as far out but as expected for this PWV; <span class="st st-better">better</span> as far out on the good side; '
          '<span class="st st-normal">normal</span> otherwise; <span class="st st-watch">watch</span> a departure on fewer than '
          f'{S.MIN_GROUPS_ANOM} groups.</p>')

REPORT = Template(r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title><script src="{{ plotly_js }}"></script><style>{{ css }} :root{--accent:{{ color }}}</style></head><body>
<header><h1>{{ title }}</h1><nav>{% if prev %}<a href="../{{ prev }}/report.html">← {{ prev }}</a>{% endif %}<a href="../../index.html">{{ scope }} reports</a><a href="../../../index.html">all</a>{% if next %}<a href="../{{ next }}/report.html">{{ next }} →</a>{% endif %}</nav></header>
<main>
<div class="head">{% for h in head %}<p>{{ h|safe }}</p>{% endfor %}</div>
<p class="note">{{ window_note }}</p>
{{ legend|safe }}
{% for sec in sections %}<h2>{{ sec.id }} {{ sec.title }}</h2>
{% if compact %}<table><tr><th>Quantity</th>{% for c in cols %}<th style="text-align:center">{{ c }}</th>{% endfor %}</tr>
{% for r in sec.rows %}<tr><td>{{ r.label|safe }}</td>{% for x in r.cells %}<td class="num" title="usual {{ x.usual|striptags }}{% if x.exp %}; expected at this PWV {{ x.exp }}{% endif %}">{{ x.value }}<br>{{ x.tag|safe }}</td>{% endfor %}</tr>{% endfor %}
</table><p class="note">Hover a value for its usual range and the value expected at this PWV; the per-platform reports have the range bars.</p>
{% else %}<table><tr><th>Quantity</th>{% for c in cols %}<th colspan="4" style="text-align:center">{{ c }}</th>{% endfor %}</tr>
<tr><th></th>{% for c in cols %}<th>This interval</th><th>Usual</th><th>At this PWV</th><th></th>{% endfor %}</tr>
{% for r in sec.rows %}<tr><td>{{ r.label|safe }}</td>{% for x in r.cells %}<td class="num">{{ x.value }}</td><td class="num">{{ x.usual|safe }}</td><td class="num">{{ x.exp }}</td><td>{{ x.bar|safe }} {{ x.tag|safe }}</td>{% endfor %}</tr>{% endfor %}
</table>{% endif %}
{% if sec.note %}<p class="note">{{ sec.note|safe }}</p>{% endif %}
{% for f in sec.figs %}<div id="{{ f.id }}"></div><p class="note">{{ f.note|safe }}</p>{% endfor %}
{% endfor %}
<h2>Files</h2><p class="note"><a href="data.json">data.json</a>: every number on this page. Generated {{ generated }} by <code>sat_quality_reports.py</code> from the ISO-SAT v4 260702 archives,
stats DBs and preprocessing logs, the loaded-detector sweeps, the site obsdb and the APEX PWV archive. {{ wiki_note }}</p>
</main><script>
const FIGS = {{ figs|safe }}; const CFG = {responsive: true, displaylogo: false};
for (const [id, f] of Object.entries(FIGS)) { const el = document.getElementById(id); if (!el) continue;
  if (f && f.data.some(t => (t.x && t.x.length) || (t.z && t.z.length))) Plotly.newPlot(id, f.data, f.layout, CFG);
  else { el.innerHTML = '<p class="note">(no data for this plot)</p>'; } }
</script></body></html>""")

INDEX = Template(r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title><style>{{ css }} :root{--accent:{{ color }}} td a{white-space:nowrap}</style></head><body>
<header><h1>{{ title }}</h1><nav>{% if up %}<a href="../index.html">all</a>{% endif %}</nav></header><main>
{% if intro %}<p>{{ intro|safe }}</p>{% endif %}
{% for blk in blocks %}<h2>{{ blk.title|safe }}</h2>{% if blk.text %}<p>{{ blk.text|safe }}</p>{% endif %}
{% if blk.rows %}<table><tr><th>Interval</th><th>Groups</th><th>Reach archive</th><th>Median PWV</th><th>Worse</th><th>Weather</th><th>Wafer notes</th></tr>
{% for r in blk.rows %}<tr><td><a href="{{ r.href }}">{{ r.interval }}</a></td><td class="num">{{ r.n_groups }}</td><td class="num">{{ r.archive }}</td><td class="num">{{ r.pwv }}</td>
<td class="num">{% if r.n_worse %}<span class="st st-worse">{{ r.n_worse }}</span>{% else %}0{% endif %}</td><td class="num">{{ r.n_weather }}</td><td class="num">{{ r.n_wafer }}</td></tr>{% endfor %}</table>{% endif %}
{% endfor %}</main></body></html>""")


# ------------------------------------------------------------------ rendering one report

TREND = ('Gold: this interval, shown with the {ctx} before it. Small points: each observation; thin line: daily; '
         'squares: weekly. Shaded band and dashed line: the typical week (25–75% and median of weekly values since the baseline '
         'start, low-data weeks left out). Dotted / dash-dot: baseline / goal where the wiki page has them. Choose the quantity in the menu.')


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


def render(scope, pls, cad, a0, a1, labels, k, root, generated):
    combined = len(pls) > 1
    cols, evs = [], []
    evaluated = {p: pl.evaluate(a0, a1) for p, pl in pls.items()}
    for p, pl in pls.items():
        for b in BANDS[p]:
            cols.append(f'{p} {b}' if combined else b)
            evs.append(evaluated[p][b])
    pwv_e = evs[0].get('pwv', {})
    wn = []
    for p, pl in pls.items():
        wn += [(f'{p} ' if combined else '') + n for n in wafer_notes(pl, a0, a1)]
    head = headline(None, {c: e for c, e in zip(cols, evs)}, wn, pwv_e)
    figs, sections = {}, []
    one = next(iter(pls.values()))
    trend_note = TREND.format(ctx='8 weeks' if cad == 'weekly' else '6 months')
    for sid, title in SECTIONS:
        sec = dict(id=sid, title=title, rows=section_rows(cols, evs, sid), figs=[])
        if sid == '1.1' and not combined:
            figs['f_presence'] = fig_presence(one, a0, a1)
            sec['figs'].append(dict(id='f_presence', note='Which wafers were in each day\'s CMB observations (black box: this interval; '
                                                          'the two weeks before it for context). Red: the wafer was missing from the data, not a weather effect.'))
            f, fp_note = fig_fp_map(one.p, a0, a1)
            if f:
                figs['f_fpmap'] = f
                sec['figs'].append(dict(id='f_fpmap', note='Where on the focal plane the detector-hours came from. Each point is one '
                                        'detector: its detector-hours in this interval (CMB observations in which it survived preprocessing) '
                                        'divided by the interval\'s CMB observing hours, then by the median of that fraction over the band\'s '
                                        'detectors that were kept at least once. Red: a detector kept much less than usual. Never kept: black x, '
                                        'loaded but cut in every observation of the interval; purple +, never loaded (not in any '
                                        'preprocessing group: not tuned/biased, or no det_match/det_cal); grey x where that split is not '
                                        'available yet. Wafers absent all interval are not drawn. Click a legend entry to show or hide '
                                        'that layer (it applies to both bands). A red patch that '
                                        'is not red in other intervals is a part of the focal plane that went bad in this one. '
                                        + html.escape(fp_note)))
        if sid == '1.2':
            figs['f_top'] = fig_trend(pls, ['yield', 'map_eff', 'net', 'array_net', 'depth', 'flag_total', 'obs_count', 'obs_hours', 'pwv'], a0, a1, '', cad)
            sec['figs'].append(dict(id='f_top', note=trend_note))
        if sid == '2.1':
            figs['f_attr'] = fig_trend(pls, ['archive_frac', 'lost_before_init', 'lost_init_to_proc', 'lost_noise', 'lost_noisy_subscan_flags',
                                              'lost_cut_bad_dist', 'lost_ptp_flags', 'lost_no_metadata'], a0, a1, '% of expected groups', cad)
            sec['figs'].append(dict(id='f_attr', note=trend_note))
            if not combined:
                figs['f_daily'] = fig_daily(one, a0, a1)
                sec['figs'].append(dict(id='f_daily', note='Groups per day in this interval, by outcome.'))
        if sid == '2.2':
            figs['f_cuts'] = fig_trend(pls, ['start_frac', 'yield_g', 'cut_noise', 'cut_noisy_subscan_flags', 'cut_ptp_flags',
                                              'cut_detcal_nan_cuts', 'cut_det_bias_flags', 'cut_cut_bad_dist'], a0, a1, '% of 860 per wafer', cad)
            sec['figs'].append(dict(id='f_cuts', note=trend_note))
        if sid == '2.3':
            figs['f_flags'] = fig_trend(pls, ['flag_total', 'flag_noisy_subscan', 'flag_turnaround', 'flag_smurfgaps'], a0, a1, '% of samples', cad)
            sec['figs'].append(dict(id='f_flags', note=trend_note))
        if sid == '2.4':
            figs['f_eff'] = fig_trend(pls, ['obs_eff_curve1', 'obs_eff_curve2', 'obs_eff_curve3', 'preproc_eff', 'loading_obs', 'retention'],
                                       a0, a1, '%', cad)
            sec['figs'].append(dict(id='f_eff', note=trend_note))
            if not combined:
                figs['f_month'] = fig_monthly_bars(one, a0, a1)
                sec['figs'].append(dict(id='f_month', note='Monthly detector-hours acquired and retained, and retention (line), as on the wiki page.'))
        if sid == '3':
            sec['note'] = ('Pass criteria: the two dry-observation rows take the median over this interval\'s observations with APEX PWV &lt; 2 mm '
                           '(the wiki\'s cut), so the weather is held fixed. The status compares it with the same median in earlier windows; '
                           'the outlined pill compares it with the wiki baseline and goal (yield 70% / 80%; NET per band from the noise model). '
                           'Hover the pill for the numbers.')
        if sid == '3' and not combined:
            for key, unit, ylo, yhi in [('net', 'NET per obs [µK√s]', None, None), ('yield', 'yield per obs [%]', 0, 100)]:
                fid = f'f_pwv_{key}'
                f = fig_obs_vs_pwv(one, a0, a1, key, unit, ylo, yhi)
                if f:
                    figs[fid] = f
                    sec['figs'].append(dict(id=fid, note=f'{unit} against APEX PWV. Line and shaded band: median and middle half (25–75%) of every '
                                                         'baseline observation in each PWV bin; points: this interval. A point outside the band at its PWV is '
                                                         'unusual for the weather. Dotted / dash-dot: wiki baseline / goal; dashed vertical: the 2 mm cut; '
                                                         '▲/▼: outside the plotted range.'))
            f = fig_hist(one, a0, a1, 'net', 'NET per obs [µK√s]')
            if f:
                figs['f_hist_net'] = f
                sec['figs'].append(dict(id='f_hist_net', note='Distribution of per-observation NET: history (filled) and this interval (outline).'))
        if sid == '5':
            figs['f_pwv'] = fig_pwv(one, a0, a1)
            sec['figs'].append(dict(id='f_pwv', note='APEX PWV through the whole interval, including when not observing. The green strip along '
                                                     'the bottom marks when CMB observations were running.'))
        sections.append(sec)
    n_worse = sum(1 for e in evs for x in e.values() if isinstance(x, dict) and x.get('status') == 'worse')
    n_weather = sum(1 for e in evs for x in e.values() if isinstance(x, dict) and x.get('status') == 'weather')
    L = a1 - a0
    base = ', '.join(f'{p} from {S.PLATFORMS[p]["base_start"] or iso(pl.st["t"].min())}' for p, pl in pls.items())
    window_note = (f'{cad.capitalize()} interval {iso(a0, "%Y-%m-%d %H:%M")} to {iso(a1, "%Y-%m-%d %H:%M")} UTC. "Usual" = every earlier {L / DAY:g}-day '
                   f'window with a normal amount of data, stepped by a week, since the baseline start ({base}). '
                   f'Time plots show the interval and the {"8 weeks" if cad == "weekly" else "6 months"} before it.')
    d = f'{root}/{scope}/{cad}/{labels[k]}'
    os.makedirs(d, exist_ok=True)
    title = f'{scope} · {cad} data-quality report · {iso(a0)} to {iso(a1 - 1)}'
    have_wiki = all(pl.wiki for pl in pls.values())
    page = REPORT.render(title=title, plotly_js=PLOTLY_JS, css=CSS, color='#172B4D' if combined else S.PLATFORMS[scope]['color'],
                         prev=labels[k - 1] if k > 0 else None, next=labels[k + 1] if k + 1 < len(labels) else None, scope=scope,
                         head=head, window_note=window_note, legend=LEGEND, sections=sections, cols=cols, generated=generated, compact=combined,
                         figs=json.dumps(clean(figs)),
                         wiki_note='' if have_wiki else 'The long-term archive (build step) was not available, so yield, mapping efficiency, NET, '
                                                         'array NET, depth and observing efficiency are missing.')
    open(f'{d}/report.html', 'w').write(page)
    data = dict(scope=scope, cadence=cad, start=iso(a0, '%Y-%m-%dT%H:%M:%SZ'), stop=iso(a1, '%Y-%m-%dT%H:%M:%SZ'), generated=generated,
                columns=cols, metrics={c: e for c, e in zip(cols, evs)}, headline=head)
    json.dump(clean(data), open(f'{d}/data.json', 'w'))
    n_groups = sum(int(((pl.st['t'] >= a0) & (pl.st['t'] < a1)).sum()) for pl in pls.values())
    arch = np.nanmean([e['archive_frac']['value'] for e in evs if np.isfinite(e['archive_frac'].get('value', np.nan))])
    return dict(label=f'{cad} / {labels[k]}', cadence=cad, interval=labels[k], rel_path=f'{cad}/{labels[k]}/report.html',
                n_groups=n_groups, archive=fmt('archive_frac', arch), pwv=fmt('pwv', pwv_e.get('value', np.nan)),
                n_worse=n_worse, n_weather=n_weather, n_wafer=len(wn))


def intervals(cad, start, stop):
    out, a = [], dt.datetime.fromtimestamp(ts(start), UTC)
    while True:
        b = a + dt.timedelta(days=7) if cad == 'weekly' else (a.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        if b.timestamp() > stop:
            return out
        out.append((a.timestamp(), b.timestamp()))
        a = b


def write_indexes(root, scope, entries, color, generated):
    mpath = f'{root}/{scope}/manifest.json'
    old = [r for r in (json.load(open(mpath)) if os.path.exists(mpath) else []) if 'interval' in r
           and not r['label'].endswith('latest') and not any(r['rel_path'] == n['rel_path'] for n in entries)]
    allr = sorted(old + entries, key=lambda r: (r['cadence'], r['interval']), reverse=True)
    man = []
    for cad in ('weekly', 'monthly'):
        rs = [r for r in allr if r['cadence'] == cad]
        if rs:
            man.append(dict(rs[0], label=f'{cad} / latest'))
            man += rs
    json.dump(man, open(mpath, 'w'), indent=1)
    blocks = [dict(title=cad.capitalize(), rows=[dict(r, href=r['rel_path']) for r in allr if r['cadence'] == cad]) for cad in ('weekly', 'monthly')]
    open(f'{root}/{scope}/index.html', 'w').write(INDEX.render(title=f'{scope} data-quality reports', css=CSS, color=color, up=True,
                                                                blocks=[b for b in blocks if b['rows']]))
    return man


def cmd_render(args):
    generated = dt.datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')
    if args.stop:
        stop = ts(args.stop)
    else:
        last = max(sqlite3.connect(f'file:{S.CUTS}/{p}_260702/databases/iso_v4_{p}_260702.sqlite?mode=ro', uri=True)
                   .execute('select max(timestamp) from obs').fetchone()[0] for p in args.platforms)
        stop = ts(iso(last)) + DAY
    plan = {c: intervals(c, args.weekly_start if c == 'weekly' else args.monthly_start, stop) for c in args.cadence}
    pls = {}
    for p in args.platforms:
        pls[p] = Platform(p, load_platform(p, stop))
        print(f'{p}: loaded ({"with" if pls[p].wiki else "without"} long-term wiki series)')
    scopes = [(p, {p: pls[p]}) for p in args.platforms] + ([('combined', pls)] if len(pls) > 1 else [])
    top = []
    for scope, sp in scopes:
        entries = []
        for cad, ivs in plan.items():
            labels = [f'{d8(a)}_{d8(b)}' for a, b in ivs]
            for k, (a0, a1) in enumerate(ivs):
                r = render(scope, sp, cad, a0, a1, labels, k, args.output_root, generated)
                entries.append(r)
                print(f'{scope} {cad} {labels[k]}: {r["n_groups"]} groups, {r["n_worse"]} worse, {r["n_weather"]} weather, {r["n_wafer"]} wafer notes')
        man = write_indexes(args.output_root, scope, entries, '#172B4D' if scope == 'combined' else S.PLATFORMS[scope]['color'], generated)
        top.append(dict(title=f'<a href="{scope}/index.html">{"All three SATs" if scope == "combined" else scope}</a>',
                        text=' · '.join(f'latest {r["cadence"]}: <a href="{scope}/{r["rel_path"]}">{r["interval"]}</a> '
                                        f'({r["n_worse"]} worse, {r["n_weather"]} weather)' for r in man if r['label'].endswith('latest'))))
    open(f'{args.output_root}/index.html', 'w').write(INDEX.render(
        title='ISO-SAT v4 (260702) data-quality reports', css=CSS, color='#172B4D', up=False, blocks=top,
        intro=f'Weekly (Sunday to Sunday, UTC) and monthly reports per SAT and for all three together. Each quantity from the wiki data summary '
              f'is compared with its own history. Generated {generated}.'))
    print(f'-> {args.output_root}/index.html')


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('build')
    b.add_argument('--platforms', nargs='+', default=list(S.PLATFORMS))
    b.add_argument('--output-root', default=ROOT)
    b.add_argument('--only', choices=['wiki', 'fp'], help='build only the wiki series or only the focal-plane detector-hours')
    r = sp.add_parser('render')
    r.add_argument('--platforms', nargs='+', default=list(S.PLATFORMS))
    r.add_argument('--cadence', nargs='+', default=['weekly', 'monthly'], choices=['weekly', 'monthly'])
    r.add_argument('--weekly-start', default='2026-09-27', help='a Sunday')
    r.add_argument('--monthly-start', default='2026-08-01')
    r.add_argument('--stop', help='YYYY-MM-DD; default: day after the newest group')
    r.add_argument('--output-root', default=ROOT)
    a = ap.parse_args()
    ROOT = a.output_root
    if a.cmd == 'build':
        for p in a.platforms:
            if a.only != 'fp':
                build_longterm(p, LONGTERM_ROOT)
            if a.only != 'wiki':
                build_fp_dethours(p, LONGTERM_ROOT)
    else:
        cmd_render(a)


if __name__ == '__main__':
    main()
