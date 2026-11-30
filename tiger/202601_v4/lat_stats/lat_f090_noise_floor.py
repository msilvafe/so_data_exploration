"""Per-detector white noise *before* the LAT `noise` cut, for a sample of
Sep-Dec 2025 f090/f150 groups in the lat_20261114 archive.

The preprocess archive stores the unrestricted ``full_aman``, so
``noiseT.white_noise`` is filled for every detector that entered the `noise`
step (dets cut earlier are 0). No TOD is loaded: this reads the archive h5
entries and the context metadata (abscal, relcal, det_cal) only.

    python3 lat_f090_noise_floor.py collect   # writes dets.npz + groups.csv
    python3 lat_f090_noise_floor.py summary   # prints the tables

White noise in pW (before abscal) = wn_K / (abscal_cmb * rel_factor), since
the pipeline multiplies the pW signal by abscal.abscal_cmb then relcal.rel_factor.
"""
import os
import sys
import sqlite3
import numpy as np

ARCH = '/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/preprocessing/lat_20261114/'
STATS_DB = ('/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/'
            'lat_20261114/databases/cuts_stats_lat_20261114.sqlite')
CTX = '/home/ms3067/repos/iso-lat/quack/contexts/use_this_local_20261114.yaml'
OUT = '/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/lat_f090_noise_floor/'

T0 = 1756684800  # 2025-09-01 00:00 UTC
TUBES = ['lati1', 'lati3', 'lati4', 'lati6']
BANDS = ['f090', 'f150']
WAFERS = ['ws0', 'ws1', 'ws2']
N_PER_MONTH = 2  # obs per tube per month -> 8 obs x 6 groups = 48 groups/tube
MONTHS = [(1756684800, 1759276800), (1759276800, 1761955200),
          (1761955200, 1764547200), (1764547200, 1767225600)]  # Sep..Dec
MIN_NOISE = {'f090': 2.5e-4, 'f150': 2.5e-4}
MAX_NOISE = {'f090': 9.0e-4, 'f150': 9.0e-4}


def pick_obs(seed=0):
    """Obs (per tube) in which all 6 MF (wafer, band) groups entered `noise`."""
    rng = np.random.default_rng(seed)
    con = sqlite3.connect(STATS_DB)
    picks = []
    for tube in TUBES:
        for lo, hi in MONTHS:
            rows = con.execute(
                "select obs_id from obs where obs_id like ? and timestamp>=? "
                "and timestamp<? and band in ('f090','f150') "
                "and det_33_psd_ndets>0 group by obs_id having count(*)=6",
                (f'%_{tube}_%', lo, hi)).fetchall()
            obs = sorted(r[0] for r in rows)
            if obs:
                picks += list(rng.choice(obs, size=min(N_PER_MONTH, len(obs)),
                                         replace=False))
    con.close()
    return sorted(picks)


def collect():
    from sotodlib import core
    os.makedirs(OUT, exist_ok=True)
    ctx = core.Context(CTX)
    acon = sqlite3.connect(ARCH + 'process_archive.sqlite')
    scon = sqlite3.connect(STATS_DB)
    cols = {k: [] for k in ['obs_id', 'tube', 'wafer', 'band', 'stream_id',
                            'readout_id', 'wn_K', 'abscal_cmb', 'abscal_rj',
                            'rel_factor', 'p_bias', 'p_sat', 'r_frac']}
    groups = []
    for obs_id in pick_obs():
        tube = obs_id.split('_')[2]
        for wafer in WAFERS:
            for band in BANDS:
                n_psd, n_noise = scon.execute(
                    "select det_33_psd_ndets, det_34_noise_ndets from obs "
                    "where obs_id=? and wafer=? and band=?",
                    (obs_id, wafer, band)).fetchone()
                row = acon.execute(
                    "select m.dataset, f.name from map m join files f on "
                    "f.id=m.file_id where m.`obs:obs_id`=? and "
                    "m.`dets:wafer_slot`=? and m.`dets:wafer.bandpass`=?",
                    (obs_id, wafer, band)).fetchone()
                if row is None:  # e.g. all dets lost at `noise` -> not saved
                    groups.append((obs_id, tube, wafer, band, n_psd, n_noise, -1))
                    continue
                p = core.AxisManager.load(ARCH + row[1], row[0])
                wn = np.asarray(p.noiseT.white_noise)
                entered = np.isfinite(wn) & (wn > 0)
                groups.append((obs_id, tube, wafer, band, n_psd, n_noise,
                               int(entered.sum())))
                m = ctx.get_meta(obs_id, dets={'wafer_slot': wafer,
                                               'wafer.bandpass': band})
                idx = {d: i for i, d in enumerate(m.dets.vals)}
                sel = np.where(entered)[0]
                mi = np.array([idx[d] for d in p.dets.vals[sel]])
                n = len(sel)
                cols['obs_id'] += [obs_id] * n
                cols['tube'] += [tube] * n
                cols['wafer'] += [wafer] * n
                cols['band'] += [band] * n
                cols['stream_id'] += list(m.det_info.stream_id[mi])
                cols['readout_id'] += list(p.dets.vals[sel])
                cols['wn_K'] += list(wn[sel])
                cols['abscal_cmb'] += list(m.abscal.abscal_cmb[mi])
                cols['abscal_rj'] += list(m.abscal.abscal_rj[mi])
                cols['rel_factor'] += list(m.relcal.rel_factor[mi])
                cols['p_bias'] += list(m.det_cal.p_bias[mi])
                cols['p_sat'] += list(m.det_cal.p_sat[mi])
                cols['r_frac'] += list(m.det_cal.r_frac[mi])
        print(obs_id, 'done', flush=True)
    np.savez(OUT + 'dets.npz', **{k: np.asarray(v) for k, v in cols.items()})
    with open(OUT + 'groups.csv', 'w') as f:
        f.write('obs_id,tube,wafer,band,db_psd_ndets,db_noise_ndets,arch_entered\n')
        for g in groups:
            f.write(','.join(map(str, g)) + '\n')
    print('wrote', OUT)


def summary():
    d = dict(np.load(OUT + 'dets.npz'))
    g = np.genfromtxt(OUT + 'groups.csv', delimiter=',', names=True, dtype=None,
                      encoding=None)
    ok = g['arch_entered'] >= 0
    print(f"groups: {len(g)} sampled, {ok.sum()} in archive, "
          f"{(~ok).sum()} not saved; obs: {len(np.unique(g['obs_id']))}")
    print("archive entered == DB psd_ndets in",
          (g['arch_entered'][ok] == g['db_psd_ndets'][ok]).sum(), "of", ok.sum())
    band = d['band']
    lo = np.array([MIN_NOISE[b] for b in band])
    hi = np.array([MAX_NOISE[b] for b in band])
    fmin = d['wn_K'] < lo
    fmax = d['wn_K'] > hi
    cut = fmin | fmax
    # cross-check survivors against the DB det_34 counts
    kept_calc = {}
    for o, w, b in zip(d['obs_id'][~cut], d['wafer'][~cut], band[~cut]):
        kept_calc[(o, w, b)] = kept_calc.get((o, w, b), 0) + 1
    match = sum(kept_calc.get((r['obs_id'], r['wafer'], r['band']), 0)
                == r['db_noise_ndets'] for r in g[ok])
    print("recomputed survivors == DB noise_ndets in", match, "of", ok.sum())

    wn_pW = d['wn_K'] / (d['abscal_cmb'] * d['rel_factor'])

    print("\n== Cut split by band/tube (dets entering `noise`) ==")
    print(f"{'band':5} {'tube':6} {'entered':>8} {'cut':>6} {'cut%':>6} "
          f"{'<min%':>6} {'>max%':>6} {'min/cut':>8} {'wnK_q10':>8} "
          f"{'wnK_q50':>8}")
    for b in BANDS:
        for t in TUBES + ['all']:
            s = (band == b) & ((d['tube'] == t) | (t == 'all'))
            ne, nc = s.sum(), cut[s].sum()
            q10, q50 = np.percentile(d['wn_K'][s], [10, 50]) * 1e6
            print(f"{b:5} {t:6} {ne:8d} {nc:6d} {100*nc/ne:6.1f} "
                  f"{100*fmin[s].sum()/ne:6.1f} {100*fmax[s].sum()/ne:6.1f} "
                  f"{fmin[s].sum()/max(nc,1):8.2f} {q10:8.0f} {q50:8.0f}")

    print("\n== Per wafer (stream): abscal, white noise in K and pW ==")
    print(f"{'band':5} {'tube':6} {'ws':4} {'stream':9} {'n':>5} {'abscal_cmb':>10} "
          f"{'relcal50':>8} {'wnK_q50':>8} {'wnpW_q50':>8} {'<min%':>6} {'>max%':>6}")
    for b in BANDS:
        for t in TUBES:
            for w in WAFERS:
                s = (band == b) & (d['tube'] == t) & (d['wafer'] == w)
                if not s.any():
                    continue
                st = '/'.join(np.unique(d['stream_id'][s]))
                ab = np.unique(np.round(d['abscal_cmb'][s], 2))
                abs_ = '/'.join(f'{a:.2f}' for a in ab)
                print(f"{b:5} {t:6} {w:4} {st:9} {s.sum():5d} {abs_:>10} "
                      f"{np.median(d['rel_factor'][s]):8.3f} "
                      f"{np.median(d['wn_K'][s])*1e6:8.0f} "
                      f"{np.median(wn_pW[s])*1e6:8.1f} "
                      f"{100*fmin[s].mean():6.1f} {100*fmax[s].mean():6.1f}")

    print("\n== Band level (dets entering `noise`) ==")
    for b in BANDS:
        s = band == b
        print(f"{b}: median abscal_cmb {np.median(d['abscal_cmb'][s]):.2f} K/pW, "
              f"abscal_rj {np.median(d['abscal_rj'][s]):.2f}, "
              f"median rel_factor {np.median(d['rel_factor'][s]):.3f}, "
              f"wn_K q10/q50/q90 "
              f"{'/'.join(f'{x:.0f}' for x in np.percentile(d['wn_K'][s],[10,50,90])*1e6)} uK/rtHz, "
              f"wn_pW q10/q50/q90 "
              f"{'/'.join(f'{x:.1f}' for x in np.percentile(wn_pW[s],[10,50,90])*1e6)} aW/rtHz, "
              f"median p_bias {np.nanmedian(d['p_bias'][s]):.2f} pW, "
              f"NET(all entering) {np.median(d['wn_K'][s])/np.sqrt(2)*1e6:.0f} uKrts, "
              f"NET(survivors) {np.median(d['wn_K'][s & ~cut])/np.sqrt(2)*1e6:.0f} uKrts")

    print("\n== Rank correlation, per wafer-band: abscal_cmb vs fraction failing min ==")
    from scipy.stats import spearmanr
    for b in BANDS:
        xs, ys = [], []
        for st in np.unique(d['stream_id'][band == b]):
            s = (band == b) & (d['stream_id'] == st)
            xs.append(np.median(d['abscal_cmb'][s]))
            ys.append(fmin[s].mean())
        r = spearmanr(xs, ys)
        print(f"{b}: {len(xs)} wafers, spearman rho={r.statistic:.2f} p={r.pvalue:.3f}")

    print("\n== Alternative f090 lower limits (fraction of entering f090 dets cut by min) ==")
    s = band == 'f090'
    for lim in [250, 225, 200, 175, 150]:
        print(f"  min {lim} uK/rtHz: {100*(d['wn_K'][s] < lim*1e-6).mean():5.1f}%")
    s150 = band == 'f150'
    print(f"  f150 at 250: {100*(d['wn_K'][s150] < 2.5e-4).mean():5.1f}%")
    for b in BANDS:
        s = band == b
        print(f"  {b}: min limit / median wn_K = {MIN_NOISE[b]/np.median(d['wn_K'][s]):.2f}; "
              f"in pW the 250 uK limit = "
              f"{2.5e-4/np.median(d['abscal_cmb'][s]*d['rel_factor'][s])*1e6:.1f} aW/rtHz")


if __name__ == '__main__':
    {'collect': collect, 'summary': summary}[sys.argv[1]]()
