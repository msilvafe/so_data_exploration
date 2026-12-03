#!/usr/bin/env python3
"""Every number on the lat_20261130 data-summary page -> <analysis>/lat_summary_lat_20261130.json (+ printout).

Adapted from tiger/202601_v4/lat_stats/lat_summary.py for the NERSC full/v1 run: post-alignment data (from 2025-09-01), eras and
months, 6 bands (LF counts only), designed detectors by month from obsdb, relcal-pW noise (no abscal), and the
two fixes the brief asks for (flagged / total_samples; flagged samples removed from mapping efficiency).
Definitions: lat_full_common.py. Light sqlite + text reads; run under srun, not on a login node.

Usage: python lat_full_summary.py [--out DIR]
"""
import argparse
import collections
import json
import os
import sqlite3

import numpy as np

import lat_full_common as C


def period_calendar(a, b, ndes, band):
    """sum over months of designed x seconds of the month inside [a, b)."""
    tot, m = 0.0, C.month_start(a)
    while m.timestamp() < b:
        nxt = C.utc(m.year + (m.month == 12), m.month % 12 + 1, 1).timestamp()
        lo, hi = max(a, m.timestamp()), min(b, nxt)
        if hi > lo:
            tot += ndes.get((m.strftime('%Y-%m'), band), 0) * (hi - lo)
        m = C.ts2dt(nxt)
    return tot


def sat_pwv_metrics(R, band, a, b, D, S):
    """The SAT wiki's PWV pieces for one band and period (C.DRY_PWV = 2 mm, zenith APEX):
      2.1b  share of groups left out by 'PWV < 2 mm and N_dets > 10' (N_dets: final detectors of the tube-obs in
            this band, summed over its UFMs; a group that never reached the archive counts 0; a missing PWV is
            not left out, as in sat_quality_reports.load_platform)
      2.4   observing efficiency, % of calendar time, per scan (tube-obs starting within 300 s; the scan's time is
            the union of its tube-obs with this band): curve 1 all scans with final detectors > 0; curve 2 + scan
            PWV < 2 mm (missing counts as dry, as the SAT wiki) and final detectors > 10; curve 3 curve 2 x the
            unflagged share of its samples
      3     dry only (PWV < 2 mm, PWV known): yield (mean over scans, as 'yield') and NET-equivalent (group median)
    """
    d = {}
    nb = collections.defaultdict(float)
    for r in R:
        nb[r['o']] += r['nf'] if r['ok'] else 0.0
    fp = np.array([r['pwv'] is not None and r['pwv'] >= C.DRY_PWV for r in R])
    fd = np.array([nb[r['o']] <= 10 for r in R])
    if len(R):
        d['filt_any'] = 100 * float((fp | fd).mean())
        d['filt_pwv'] = 100 * float(fp.mean())
        d['filt_dets'] = 100 * float(fd.mean())
    U = C.scan_units(R, D).values()
    c1 = sum(u['dur'] for u in U if u['c1'])
    c2 = sum(u['dur'] for u in U if u['c2'])
    c3 = sum(u['dur'] * u['unflag'] for u in U if u['c2'])
    d['obs_eff_curve1'], d['obs_eff_curve2'], d['obs_eff_curve3'] = (100 * x / (b - a) for x in (c1, c2, c3))
    dry = lambda k: D['scan_pwv'].get(k) is not None and D['scan_pwv'][k] < C.DRY_PWV
    if S is not None:
        ys = [y for k, y in S if dry(k)]
        if ys:
            d['yield_dry'] = 100 * float(np.mean(ys))
            d['n_scans_dry'] = len(ys)
    g = [r['wn'] / np.sqrt(2) * C.TO_AW for r in R if r['ok'] and r['nf'] > 10 and r['wn'] and r['wn'] > 0
         and r['pwv'] is not None and r['pwv'] < C.DRY_PWV]
    if g:
        d['net_aw_median_dry'] = float(np.median(g))
        d['n_noise_groups_dry'] = len(g)
    return d


def band_stats(R, band, a, b, D, loaded, ids_sel):
    """All per-band numbers for one period. R: DB rows of this band in the period."""
    info, ndes = D['info'], D['ndes']
    A = [r for r in R if r['ok']]
    d = dict(expected=len(R), reached=len(A))
    d['lost'] = d['expected'] - d['reached']
    tob = collections.defaultdict(bool)
    for r in R:
        tob[r['o']] |= r['ok']
    d['tube_obs'] = len(tob)
    d['tube_obs_none'] = sum(not v for v in tob.values())
    designed = band in C.MFUHF

    # per-scan sums (groups with > 10 final dets count toward yield, as on the lat_20261114 page)
    S = collections.defaultdict(lambda: dict(start=0., fin=0., fin10=0., steps=0., month=None))
    nsteps = len(D['detcols']) - 1
    for r in A:
        s = S[r['scan']]
        if s['month'] is None:
            # month of the scan's first start (all tube-obs of the scan), not of this row
            s['month'] = C.month_key(D['scan_start'][r['scan']])
            s['steps'] = np.zeros(nsteps)
        s['start'] += r['n0']
        s['fin'] += r['nf']
        if r['nf'] > 10:
            s['fin10'] += r['nf']
        s['steps'] = s['steps'] + np.nan_to_num(-np.diff(r['nd']))
    sc = [s for s in S.values() if s['fin10'] > 0]
    d['n_scans'] = len(sc)
    if designed and sc:
        N = np.array([ndes[(s['month'], band)] for s in sc], float)
        d['starting'] = 100 * float(np.mean([s['start'] for s in sc] / N))
        d['final'] = 100 * float(np.mean([s['fin'] for s in sc] / N))
        d['yield'] = 100 * float(np.mean([s['fin10'] for s in sc] / N))
        d['total_cut'] = d['starting'] - d['final']
        st = 100 * np.mean([s['steps'] / n for s, n in zip(sc, N)], axis=0)
        lab = C.step_labels(D['detcols'])[1:]
        d['steps'] = sorted(((lab[i], float(st[i])) for i in range(nsteps) if st[i] > 0), key=lambda x: -x[1])
        d['ndes_range'] = [int(N.min()), int(N.max())]
    scan_yield = ([(k, s['fin10'] / ndes[(s['month'], band)]) for k, s in S.items() if s['fin10'] > 0]
                  if designed and sc else None)
    d.update(sat_pwv_metrics(R, band, a, b, D, scan_yield))
    # counts (all bands, incl. LF): per-group medians
    if A:
        d['group_start_median'] = float(np.median([r['n0'] for r in A]))
        d['group_final_median'] = float(np.median([r['nf'] for r in A]))
        d['group_final_frac'] = 100 * sum(r['nf'] for r in A) / max(1, sum(r['n0'] for r in A))
    # sample flags: disjoint counts, flagged / total_samples
    tot = sum(r['ts'] for r in A)
    if tot:
        d['flagged'] = 100 * sum(r['fl'].sum() for r in A) / tot
        d['flag_by'] = {f: 100 * sum(r['fl'][i] for r in A) / tot for i, f in enumerate(C.FLAGS)}
    # det-seconds into the map: (total_samples - flagged) / fs, groups with > 10 final dets
    good = [r for r in A if r['nf'] > 10]
    mapsec = sum((r['ts'] - r['fl'].sum()) / C.FS for r in good)
    d['det_hours_map'] = mapsec / 3600
    d['det_hours_acquired_arch'] = sum(r['n0'] * r['dur'] for r in A) / 3600
    ld_all = sum(n * dur for (o, w, bb), (n, dur) in loaded.items() if bb == band and o in ids_sel)
    keys_arch = {(r['o'], r['w'], r['b']) for r in A}
    ld_arch = sum(n * dur for k, (n, dur) in loaded.items() if k in keys_arch)
    d['det_hours_loaded'] = ld_all / 3600
    if ld_all:
        d['preproc_eff_all'] = 100 * mapsec / ld_all
    if ld_arch:
        d['preproc_eff_arch'] = 100 * mapsec / ld_arch
    if designed:
        cal = period_calendar(a, b, ndes, band)
        if cal:
            d['map_eff_period'] = 100 * mapsec / cal
            d['loading_x_observing'] = 100 * ld_all / cal
        wk = collections.defaultdict(float)
        for r in good:
            wk[C.week_start(r['t'])] += (r['ts'] - r['fl'].sum()) / C.FS
        ws = [w for w in wk]
        if ws:
            vals = [wk[w] / C.week_ndes_seconds(ndes, w, band) for w in ws if C.week_ndes_seconds(ndes, w, band) > 0]
            d['map_eff_weekly_mean'] = 100 * float(np.mean(vals))
            d['weeks_with_data'] = len(vals)
    # noise in relcal-pW: NET-equivalent per group = wn_q50 / sqrt2, in aW rt(s)
    g = [r for r in good if r['wn'] and r['wn'] > 0]
    if g:
        v = np.array([r['wn'] / np.sqrt(2) * C.TO_AW for r in g])
        d['net_aw'] = float(v.mean())
        d['net_aw_median'] = float(np.median(v))
        d['net_aw_p16_84'] = [float(x) for x in np.percentile(v, [16, 84])]
        d['n_noise_groups'] = len(g)
    # array NET-equivalent per scan. Robust version (used on the page): each group contributes n_final
    # detectors at its median noise, 1/sqrt(sum n_final / NETeq_med^2), leaving out near-zero-noise groups
    # (r['lowmed'], lat_full_common.load). The stored per-group array_noise
    # (1/sqrt(sum 1/wn^2) over detectors) is also kept, but with no noise cut in this config a few
    # detectors with near-zero white noise dominate it in some groups (probe_anomalies2.out).
    AR, AS = collections.defaultdict(float), collections.defaultdict(float)
    for r in g:
        if not r['lowmed']:
            AR[r['scan']] += r['nf'] / (r['wn'] / np.sqrt(2) * C.TO_AW) ** 2
        if r['an'] and r['an'] > 0:
            AS[r['scan']] += 1 / (r['an'] / np.sqrt(2) * C.TO_AW) ** 2
    if AR:
        d['array_net_aw'] = float(np.median([1 / np.sqrt(v) for v in AR.values()]))
    if AS:
        d['array_net_aw_stored'] = float(np.median([1 / np.sqrt(v) for v in AS.values()]))
    # per-step cut as % of the starting detectors of archived groups (defined for every band, incl. LF)
    if A:
        n0 = sum(r['n0'] for r in A)
        st = sum(np.nan_to_num(-np.diff(r['nd'])) for r in A)
        lab = C.step_labels(D['detcols'])[1:]
        d['steps_of_start'] = sorted(((lab[i], 100 * float(st[i]) / n0) for i in range(nsteps) if st[i] > 0),
                                     key=lambda x: -x[1])
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=C.ANALYSIS)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    D = C.load()
    info, rows, ids = D['info'], D['rows'], D['ids']
    out = dict(version=C.VERSION, db=C.DB, start=C.ts2dt(C.START).isoformat(), excluded=D['excluded'], n_obs=len(ids), db_rows=len(rows), n_scans=len(set(D['scan_of'].values())),
               ndes={f'{k[0]}|{k[1]}': v for k, v in sorted(D['ndes'].items())},
               ufms={f'{k[0]}|{k[1]}': sorted(v) for k, v in sorted(D['ufms'].items())},
               relcal_segments=C.relcal_segments())
    lc = sqlite3.connect(f'file:{C.LOADED}?mode=ro', uri=True)
    loaded = {(o, w, b): (n, info[o][1] - info[o][0]) for o, w, b, n in
              lc.execute('select obs_id, wafer, band, n_dets_loaded from loaded') if o in info}

    periods = collections.OrderedDict()
    periods['all'] = (min(info[o][0] for o in ids), max(info[o][1] for o in ids))
    periods.update(C.ERAS)
    for nm, a, b in C.ISO_PHASES:
        periods[nm] = (a, b)
    months = sorted({r['month'] for r in rows})
    for mk in months:
        y, m = map(int, mk.split('-'))
        periods[mk] = (C.ts(y, m, 1), C.utc(y + (m == 12), m % 12 + 1, 1).timestamp())

    by_band = collections.defaultdict(list)
    for r in rows:
        by_band[r['b']].append(r)
    cov, res = {}, {}
    for p, (a, b) in periods.items():
        sel = [o for o in ids if a <= info[o][0] < b]
        ids_sel = set(sel)
        if not sel:
            continue
        cal = b - a
        acq = C.union_seconds([(info[o][0], info[o][1]) for o in sel])
        c = dict(start=C.ts2dt(a).isoformat(), end=C.ts2dt(b).isoformat(), tube_obs=len(sel),
                 scans=len({D['scan_of'][o] for o in sel}), acquired_h=acq / 3600, weeks=cal / C.WEEK,
                 duty=100 * acq / cal, tube_hours=sum(info[o][1] - info[o][0] for o in sel) / 3600,
                 tubes=sorted({info[o][2] for o in sel}))
        for fl in C.FLAV:
            fsel = [o for o in sel if info[o][3] == fl]
            c[f'{fl}_tube_obs'] = len(fsel)
            c[f'{fl}_duty'] = 100 * C.union_seconds([(info[o][0], info[o][1]) for o in fsel]) / cal
        cov[p] = c
        for band in C.BANDS:
            R = [r for r in by_band[band] if a <= r['t'] < b]
            if R:
                res[f'{p}|{band}'] = band_stats(R, band, a, b, D, loaded, ids_sel)
    out['coverage'] = cov
    out['bands'] = res

    # per tube x band, by era: archive share, median final dets per group, NET-equivalent
    tube = {}
    for e in list(C.ERAS) + ['all']:
        for (t, band) in sorted({(r['tube'], r['b']) for r in rows}):
            R = [r for r in by_band[band] if r['tube'] == t and (e == 'all' or r['era'] == e)]
            if not R:
                continue
            A = [r for r in R if r['ok']]
            g = [r for r in A if r['nf'] > 10 and r['wn'] and r['wn'] > 0]
            tube[f'{e}|{t}|{band}'] = dict(
                expected=len(R), reached=len(A), reached_pct=100 * len(A) / len(R),
                final_median=float(np.median([r['nf'] for r in A])) if A else None,
                start_median=float(np.median([r['n0'] for r in A])) if A else None,
                net_aw_median=float(np.median([r['wn'] / np.sqrt(2) * C.TO_AW for r in g])) if g else None,
                flagged=100 * sum(r['fl'].sum() for r in A) / sum(r['ts'] for r in A) if A and sum(
                    r['ts'] for r in A) else None)
    out['tube'] = tube

    # why groups never reached the archive (last errlog entry per group)
    lostk = {(r['o'], r['w'], r['b']) for r in rows if not r['ok']}
    err = C.read_errlog(lostk)
    reason = collections.Counter()
    for r in rows:
        if r['ok']:
            continue
        k = (r['o'], r['w'], r['b'])
        why = err[k][1] if k in err else 'not attempted (in neither archive nor errlog)'
        fl = C.FLAV_OF[r['b']]
        for p in ('all', r['era'], r['month']):
            reason[f'{p}|{fl}|{why}'] += 1
    out['reasons'] = dict(reason)
    out['lost_not_in_errlog'] = sorted(f'{r["o"]} {r["w"]} {r["b"]}' for r in rows
                                       if not r['ok'] and (r['o'], r['w'], r['b']) not in err)

    # weather: zenith APEX PWV per tube-obs (as the SAT reports); bins C.PWV_BINS, per era and band; and the
    # line-of-sight bins behind the s55/s56 figures
    out['pwv_source'] = f'APEX, {C.APEX}: median of the samples during each tube-obs'
    tob = {o: (D['pwv'].get(o), C.era_of(info[o][0]), info[o][6]) for o in ids}
    out['pwv_coverage'] = {e: 100 * np.mean([p is not None for p, ee, _ in tob.values() if ee == e]) for e in C.ERAS}
    out['pwv_era'] = {}
    for e in C.ERAS:
        v = np.array([p for p, ee, _ in tob.values() if ee == e and p is not None])
        lv = np.array([p / np.sin(np.radians(el)) for p, ee, el in tob.values() if ee == e and p is not None and el])
        if len(v):
            out['pwv_era'][e] = dict(median=float(np.median(v)), p25_75=[float(x) for x in np.percentile(v, [25, 75])],
                                     dry_pct=100 * float((v < C.DRY_PWV).mean()), los_median=float(np.median(lv)),
                                     tube_obs=len(v))
    out['pwv_month'] = {}
    for mk in months:
        v = np.array([D['pwv'][o] for o in ids if C.month_key(info[o][0]) == mk and o in D['pwv']])
        n = sum(C.month_key(info[o][0]) == mk for o in ids)
        if n:
            out['pwv_month'][mk] = dict(tube_obs=n, coverage=100 * len(v) / n,
                                        median=float(np.median(v)) if len(v) else None,
                                        dry_pct=100 * float((v < C.DRY_PWV).mean()) if len(v) else None)
    out['pwv_bins'] = {f'{e}|{b}': C.pwv_bin_stats([r for r in by_band[b] if r['era'] == e])
                       for e in ('iso_post', 'aso') for b in C.BANDS if any(r['era'] == e for r in by_band[b])}
    out['pwv_los_bins'] = {f'{e}|{b}': C.pwv_bin_stats([r for r in by_band[b] if r['era'] == e], C.PWV_LOS_BINS, 'pwv_los')
                           for e in ('iso_post', 'aso') for b in C.BANDS if any(r['era'] == e for r in by_band[b])}
    # section 5.2: det_bias_flags cut (% of detectors reaching the step) per archived ASO group, by flavour and
    # zenith APEX bin (C.PWV_BINS): median, mean, groups
    bi = C.step_labels(D['detcols']).index('det_bias_flags')
    out['bias_vs_pwv'] = {}
    for fl in ('mf', 'uhf'):
        v = np.array([(r['pwv'], 100 * (r['nd'][bi - 1] - r['nd'][bi]) / r['nd'][bi - 1]) for r in rows
                      if r['ok'] and r['era'] == 'aso' and C.FLAV_OF[r['b']] == fl and r['pwv'] is not None
                      and np.isfinite(r['nd'][bi - 1]) and r['nd'][bi - 1] > 0 and np.isfinite(r['nd'][bi])])
        for lo, hi in zip(C.PWV_BINS[:-1], C.PWV_BINS[1:]):
            x = v[(v[:, 0] >= lo) & (v[:, 0] < hi), 1]
            if len(x):
                out['bias_vs_pwv'][f'{fl}|{lo}-{hi}'] = dict(median=float(np.median(x)), mean=float(x.mean()), groups=len(x))
    # daily median APEX PWV (all samples of the UTC day) 2026-10-08 - 10-20, and the share of MF+UHF detectors cut
    at, ap = D['apex']
    out['pwv_daily_oct'] = {}
    for dd in range(8, 21):
        a0 = C.ts(2026, 10, dd)
        x = ap[(at >= a0) & (at < a0 + 86400)]
        R2 = [r for r in rows if r['ok'] and a0 <= r['t'] < a0 + 86400 and r['b'] in C.MFUHF
              and np.isfinite(r['nd'][bi - 1]) and np.isfinite(r['nd'][bi])]
        rin = sum(r['nd'][bi - 1] for r in R2)
        out['pwv_daily_oct'][f'2026-10-{dd:02d}'] = dict(
            apex_median=float(np.median(x)) if len(x) else None, groups=len(R2),
            bias_cut_pct=100 * float(sum(r['nd'][bi - 1] - r['nd'][bi] for r in R2) / rin) if rin else None)
    # LF f030/f040 before and after the 2026-09-26 step, so the weather trend is not read off the step
    step = C.ts(2026, 9, 26)
    out['pwv_bins_lf_split'] = {f'aso|{b}|{w}': C.pwv_bin_stats([r for r in by_band[b] if r['era'] == 'aso'
                                                                 and ((r['t'] < step) == (w == 'before'))])
                                for b in ('f030', 'f040') for w in ('before', 'after')}

    path = f'{args.out}/lat_summary_{C.VERSION}.json'
    json.dump(out, open(path, 'w'), indent=1, default=float)
    print('wrote', path)

    # ---------------- printout
    print('excluded (before', out['start'], '):', D['excluded'])
    print(f"\nobs {out['n_obs']}  db rows {out['db_rows']}  scans {out['n_scans']}")
    print('\ncoverage')
    for p, c in cov.items():
        print(f"  {p:42s} tube-obs {c['tube_obs']:6d} (mf {c['mf_tube_obs']}, uhf {c['uhf_tube_obs']}, lf "
              f"{c['lf_tube_obs']})  scans {c['scans']:5d}  acquired {c['acquired_h']:7.0f} h  weeks "
              f"{c['weeks']:6.1f}  duty {c['duty']:5.1f}%  tubes {len(c['tubes'])}")
    print('\nperiod|band  exp  reach%  tobs_none  scans  start  cut  yield  mapeff(wk/per)  load×obs  ppeff(all/arch)'
          '  flag%  NETeq[aW√s] mean/med  aNETeq')
    f = lambda d, k, fmt='{:6.1f}': (fmt.format(d[k]) if d.get(k) is not None else '     -')
    for k, d in res.items():
        print(f"{k:44s} {d['expected']:6d} {100*d['reached']/d['expected']:5.1f} {d['tube_obs_none']:5d}/"
              f"{d['tube_obs']:5d} {d['n_scans']:5d} {f(d,'starting')} {f(d,'total_cut')} {f(d,'yield')} "
              f"{f(d,'map_eff_weekly_mean','{:6.2f}')}/{f(d,'map_eff_period','{:6.2f}')} "
              f"{f(d,'loading_x_observing')} {f(d,'preproc_eff_all')}/{f(d,'preproc_eff_arch')} "
              f"{f(d,'flagged','{:6.2f}')} {f(d,'net_aw','{:7.2f}')}/{f(d,'net_aw_median','{:7.2f}')} "
              f"{f(d,'array_net_aw','{:7.3f}')} (stored {f(d,'array_net_aw_stored','{:7.3f}')})")
    print('\nflags by type (% of total_samples)')
    for k, d in res.items():
        if '|' in k and k.split('|')[0] in ('all', *C.ERAS) and 'flag_by' in d:
            print(f"  {k:30s}", {fl: round(v, 3) for fl, v in d['flag_by'].items()})
    print('\ntop cut steps (% of designed, per scan)')
    for k, d in res.items():
        if k.split('|')[0] in ('all', *C.ERAS) and 'steps' in d:
            print(f"  {k:30s}", [(s, round(v, 2)) for s, v in d['steps'][:6]])
    print('\nper-step cut, % of starting dets of archived groups')
    for k, d in res.items():
        if k.split('|')[0] in ('all', *C.ERAS) and 'steps_of_start' in d:
            print(f"  {k:30s}", [(s, round(v, 2)) for s, v in d['steps_of_start'][:6]])
    print('\nlost-group reasons (all, by era)')
    for k in sorted(reason, key=lambda k: (k.split('|')[0], k.split('|')[1], -reason[k])):
        if k.split('|')[0] in ('all', *C.ERAS):
            print(f'  {k:90s} {reason[k]:6d}')
    print('\nSAT PWV metrics: 2.1b filter (% of groups), observing efficiency curves 1/2/3 (% of calendar), dry yield, dry NETeq')
    for k, d in res.items():
        if k.split('|')[0] in ('all', *C.ERAS) and 'filt_any' in d:
            print(f"  {k:24s} filt any/pwv/dets {f(d,'filt_any')}{f(d,'filt_pwv')}{f(d,'filt_dets')}  obs eff "
                  f"{f(d,'obs_eff_curve1')}{f(d,'obs_eff_curve2')}{f(d,'obs_eff_curve3')}  yield {f(d,'yield')} dry "
                  f"{f(d,'yield_dry')} (scans {d.get('n_scans_dry')})  NETeq med {f(d,'net_aw_median','{:7.2f}')} dry "
                  f"{f(d,'net_aw_median_dry','{:7.2f}')}")
    print('\nweather (zenith APEX):', out['pwv_source'])
    print('  coverage %', {e: round(v, 1) for e, v in out['pwv_coverage'].items()})
    for e, v in out['pwv_era'].items():
        print(f"  {e:14s} median {v['median']:.2f} mm (25-75% {v['p25_75'][0]:.2f}-{v['p25_75'][1]:.2f}), "
              f"< 2 mm {v['dry_pct']:.1f}% of tube-obs, line-of-sight median {v['los_median']:.2f}")
    for mk, v in out['pwv_month'].items():
        print(f"  {mk} tube-obs {v['tube_obs']:5d} coverage {v['coverage']:5.1f}% median {v['median'] or float('nan'):.2f} "
              f"dry {v['dry_pct'] if v['dry_pct'] is not None else float('nan'):.0f}%")
    for nm in ('pwv_bins', 'pwv_los_bins', 'pwv_bins_lf_split'):
        print(f'\n{nm}')
        for k, bins in out[nm].items():
            print(f'  {k}')
            for d in bins:
                if d['groups']:
                    c = d.get('cut', {})
                    print(f"    {d['lo']:>4}-{d['hi']:<4} groups {d['groups']:6d} reached {d.get('reached', 0):5.1f}% kept "
                        f"{d.get('kept') or 0:5.1f}% bias {c.get('det_bias_flags', 0):5.1f} glitch {c.get('glitches', 0):5.1f} "
                        f"trends {c.get('trends', 0):4.1f} flagged {d.get('flagged') or 0:5.2f}% NETeq {d.get('net_med') or float('nan'):7.2f}")
    print('\nbias cut vs zenith APEX (ASO, % of dets reaching the step): median / mean / groups')
    for k, v in out['bias_vs_pwv'].items():
        print(f"  {k:14s} {v['median']:6.1f} {v['mean']:6.1f} {v['groups']:7d}")
    print('\ndaily APEX median and MF+UHF bias cut, October 2026')
    for k, v in out['pwv_daily_oct'].items():
        print(f"  {k} APEX {v['apex_median'] if v['apex_median'] is not None else float('nan'):.2f} mm  groups {v['groups']:5d}  "
              f"bias cut {v['bias_cut_pct'] if v['bias_cut_pct'] is not None else float('nan'):5.1f}%")
    print('\nper tube, ASO era')
    for k, v in tube.items():
        if k.startswith('aso|'):
            print(f"  {k:18s} reach {v['reached_pct']:5.1f}%  start med {v['start_median']}  final med "
                  f"{v['final_median']}  NETeq med {v['net_aw_median']}  flagged {v['flagged']}")


if __name__ == '__main__':
    main()
