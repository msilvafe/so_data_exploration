"""Diagnose LAT acu_drop_flags: recompute the bookbinder ACU-gap flags from raw HK.

For each book, read the book's ancil timestamps (and its flag_az_enc/flag_el_enc if
present), load acu.acu_udp_stream az/el from the raw LAT HK files, recompute the
flags with the same rule as sotodlib.io.bookbinder.validate_mount_field (gap > 2x
median ACU spacing), and report gap statistics, the 200-sample-buffered flagged
fraction, and the linear-interpolation error for gaps of the observed lengths.

Usage: python3 acu_drops_diagnose.py OUTDIR OBS_ID [OBS_ID ...]
"""
import glob
import json
import os
import sys

import numpy as np
import so3g
from so3g import hk
from spt3g import core

ROOT = '/scratch/gpfs/SIMONSOBS/so/tracked/data'
BUFFER = 200          # acu_drop_flags buffer in detector samples (preprocess config)
GAP_RATIO = 2         # bookbinder: invalid if dt > 2 * median(dt)


def book_dir(obs_id):
    tube = obs_id.split('_')[2]
    return f'{ROOT}/{tube}/obs/{obs_id[4:9]}/{obs_id}'


def load_ancil(bdir):
    t, az, flags = [], [], {'az': [], 'el': []}
    for f in sorted(glob.glob(f'{bdir}/A_ancil_*.g3')):
        for fr in core.G3File(f):
            if 'ancil' not in fr:
                continue
            a = fr['ancil']
            t.append(np.array([x.time for x in a.times]) / core.G3Units.s)
            az.append(np.array(a['az_enc']))
            for k in flags:
                if f'flag_{k}_enc' in a:
                    flags[k].append(np.array(a[f'flag_{k}_enc'], dtype=bool))
    out = {'t': np.concatenate(t), 'az': np.concatenate(az)}
    for k, v in flags.items():
        out[f'flag_{k}'] = np.concatenate(v) if v else None
    return out


def hk_files(t0, t1):
    files = []
    for d in sorted(glob.glob(f'{ROOT}/lat/hk/hk_*_lat')):
        for f in sorted(glob.glob(f'{d}/*.g3')):
            try:
                ts = float(os.path.basename(f)[:-3])
            except ValueError:
                continue
            if t0 - 3700 <= ts <= t1 + 60:
                files.append(f)
    return files


def load_acu(files):
    sc = hk.HKArchiveScanner()
    for f in files:
        sc.process_file(f)
    arc = sc.finalize()
    fields = arc.get_fields()[0]
    names = {}
    for k, suffix in [('az', 'acu_udp_stream.Corrected_Azimuth'),
                      ('el', 'acu_udp_stream.Corrected_Elevation')]:
        match = [f for f in fields if f.endswith(suffix)]
        names[k] = match[0]
    data = arc.simple([names['az'], names['el']])
    return names, {'az': data[0], 'el': data[1]}


def recompute_flag(ht, times):
    """Same arithmetic as bookbinder.validate_mount_field + AncilProcessor.bind."""
    dt = np.diff(ht)
    med = np.median(dt)
    invalid = dt / med > GAP_RATIO
    mid = ht[:-1] + 0.5 * dt
    return np.interp(times, mid, invalid) > 0, dt, med


def buffered_frac(mask, buf=BUFFER):
    r = so3g.proj.Ranges.from_mask(mask)
    if buf:
        r = r.buffer(buf)
    return r.mask().sum() / len(mask)


def interp_error(ht, hv, k_list, n_trials=3000, seed=0):
    """Remove k consecutive ACU samples at random places and measure linear-interp error."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in k_list:
        idx = rng.integers(1, len(ht) - k - 1, n_trials)
        err = []
        for i in idx:
            lo, hi = i - 1, i + k
            tt = ht[i:i + k]
            pred = hv[lo] + (hv[hi] - hv[lo]) * (tt - ht[lo]) / (ht[hi] - ht[lo])
            err.append(np.max(np.abs(pred - hv[i:i + k])))
        err = np.array(err) * 3600.  # deg -> arcsec
        out[k] = {'p50': float(np.median(err)), 'p99': float(np.percentile(err, 99)),
                  'max': float(err.max())}
    return out


def main():
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    results = {}
    for obs_id in sys.argv[2:]:
        bdir = book_dir(obs_id)
        anc = load_ancil(bdir)
        t = anc['t']
        files = hk_files(t[0], t[-1])
        names, acu = load_acu(files)
        res = {'book_has_flags': anc['flag_az'] is not None,
               'n_det_samps': int(len(t)), 'hk_files': [os.path.basename(f) for f in files],
               'fields': names}
        rec_union = np.zeros(len(t), bool)
        for k in ['az', 'el']:
            ht, hv = acu[k]
            flag, dt, med = recompute_flag(ht, t)
            rec_union |= flag
            win = (ht[:-1] >= t[0]) & (ht[1:] <= t[-1])
            r = dt[win] / med
            gaps = r > GAP_RATIO
            res[k] = {
                'median_dt_ms': float(med * 1e3),
                'n_acu_samps_in_book': int(win.sum() + 1),
                'eff_rate_hz': float((win.sum()) / (ht[1:][win][-1] - ht[:-1][win][0])),
                'n_gaps': int(gaps.sum()),
                'gap_dt_ms_quantiles': ([float(x) for x in np.percentile(dt[win][gaps] * 1e3, [0, 50, 90, 99, 100])]
                                        if gaps.any() else None),
                'gap_ratio_hist': {lab: int(((r > a) & (r <= b)).sum()) for lab, a, b in
                                   [('2-3', 2, 3), ('3-5', 3, 5), ('5-10', 5, 10), ('10-50', 10, 50),
                                    ('50-200', 50, 200), ('>200', 200, np.inf)]},
                'n_dt_lt_half_median': int((r < 0.5).sum()),
                'n_dt_le_0': int((dt[win] <= 0).sum()),
                'total_gap_s': float(dt[win][gaps].sum()),
                'flag_raw_frac': float(flag.mean()),
            }
            if anc[f'flag_{k}'] is not None:
                res[k]['book_flag_raw_frac'] = float(anc[f'flag_{k}'].mean())
                res[k]['recomputed_vs_book_agree'] = float((anc[f'flag_{k}'] == flag).mean())
            if k == 'az':
                res['az']['interp_err_arcsec'] = interp_error(ht, hv, [2, 5, 10, 20, 50, 200])
                np.savez(f'{outdir}/{obs_id}_acu.npz', ht=ht, haz=hv, t=t, flag=flag,
                         book_flag=(anc['flag_az'] if anc['flag_az'] is not None else np.zeros(0)))
        res['recomputed_union_raw_frac'] = float(rec_union.mean())
        res['recomputed_union_buffered_frac'] = float(buffered_frac(rec_union))
        if anc['flag_az'] is not None:
            bu = anc['flag_az'] | anc['flag_el']
            res['book_union_buffered_frac'] = float(buffered_frac(bu))
        results[obs_id] = res
        print(obs_id, json.dumps(res, indent=1), flush=True)
    with open(f'{outdir}/acu_drops_diagnose.json', 'w') as f:
        json.dump(results, f, indent=1)


if __name__ == '__main__':
    main()
