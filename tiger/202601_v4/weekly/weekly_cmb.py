#!/usr/bin/env python3
"""K_CMB supplements of a weekly run's noise aggregation, next to the production _cmb files.

The weekly stats jobs write noise_aggregation_<band>.h5 for the new observations to scratch
(never into production aggregation/). Those values are in relcal'd pW, about 10x below K_CMB,
because the 260702 configs have no abscal step (see build_calibrated_noise.py). Without a
calibrated copy, the wiki figure code fell back to the stats DB's uncalibrated array-noise column
and every observation after 2026-11-02 looked ~10x quieter (first weekly run, 2026-11-15).

This writes, per platform and band,

    WEEKLY/cmb/<p>/noise_aggregation_<band>_cmb_<date>.h5

with the production _cmb layout (obs_ids, obs_wafers, obs_starts, obs_ends, det_ids,
wafer_slots, white_noise, valid, abscal), scaled by the SAME abscal product the production file
was built with (read from its `abscal_db` attribute; satp2's context names a different revision).
Observation timestamps come from the stats DB. Entries already in the production file are skipped.
load_noise_aggregation() merges these supplements; production files are only read.

    weekly_cmb.py --date 20261115 [--platforms satp1 satp2 satp3] [--overwrite]
"""
import argparse
import os
import sqlite3
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))   # repo root
from abscal_lookup import AbscalTable  # noqa: E402

CUTS = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/cuts_stats'
WEEKLY = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly'
AGG_TMP = '/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/weekly_agg'
BANDS = {'satp1': ('f090', 'f150'), 'satp2': ('f220', 'f280'), 'satp3': ('f090', 'f150')}


def dec(x):
    return x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x)


def supplement(raw, prod, stats_db, out, overwrite=False):
    if os.path.exists(out) and not overwrite:
        print(f'  {out} exists, skipping')
        return out
    with h5py.File(prod, 'r') as f:
        band = dec(f.attrs['band'])
        abscal_db = dec(f.attrs['abscal_db'])
        have = {(dec(o), dec(w)) for o, w in zip(f['obs_ids'][:], f['obs_wafers'][:])}
        dtypes = {k: f[k].dtype for k in f}
    table = AbscalTable(abscal_db)
    with h5py.File(raw, 'r') as f:
        if dec(f.attrs.get('band', band)) != band:
            sys.exit(f'band mismatch {raw} vs {prod}')
        r_obs = [dec(x) for x in f['obs_ids'][:]]
        r_waf = [dec(x) for x in f['obs_wafers'][:]]
        r_st, r_en = f['obs_starts'][:], f['obs_ends'][:]
        r_det, r_ws, r_wn = f['det_ids'][:], f['wafer_slots'][:], f['white_noise'][:]
    con = sqlite3.connect(f'file:{stats_db}?mode=ro', uri=True)
    ts = {o: t for o, t in con.execute('SELECT DISTINCT obs_id, timestamp FROM obs WHERE timestamp IS NOT NULL')}
    ents, det, ws, wn, skipped = [], [], [], [], {}
    for i, (o, w) in enumerate(zip(r_obs, r_waf)):
        if (o, w) in have or r_en[i] <= r_st[i]:
            continue
        fac = table.get(ts[o], w, band) if o in ts else None
        if fac is None:
            why = 'no timestamp' if o not in ts else 'no abscal'
            skipped[why] = skipped.get(why, 0) + 1
            continue
        sl = slice(r_st[i], r_en[i])
        ents.append((o, w, float(fac), int(r_en[i] - r_st[i])))
        det.append(r_det[sl]); ws.append(r_ws[sl]); wn.append(r_wn[sl] * fac)
    if not ents:
        print(f'  {band}: nothing to write (skipped {skipped})')
        return None
    new_wn = np.concatenate(wn)
    ends = np.cumsum([e[3] for e in ents])
    data = {
        'obs_ids': np.array([e[0] for e in ents], dtype=object),
        'obs_wafers': np.array([e[1] for e in ents], dtype=object),
        'obs_starts': (ends - np.array([e[3] for e in ents])).astype(np.int64),
        'obs_ends': ends.astype(np.int64),
        'abscal': np.array([e[2] for e in ents]),
        'det_ids': np.concatenate(det), 'wafer_slots': np.concatenate(ws),
        'white_noise': new_wn, 'valid': np.isfinite(new_wn) & (new_wn > 0),
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + '.new'
    with h5py.File(tmp, 'w') as f:
        for k, v in data.items():
            f.create_dataset(k, data=v, dtype=dtypes.get(k, v.dtype))
        f.attrs.update(dict(band=band, calibrated=True, abscal_db=abscal_db, source_file=raw,
                            production_file=prod, units='K_CMB per rtHz (apply /2*1e6 for uK_CMB*rt(s))',
                            entry_unit='obs_wafer', n_entries=len(ents), n_total_dets=int(len(new_wn)),
                            n_obs=len({e[0] for e in ents})))
    os.replace(tmp, out)
    good = data['valid']
    fa = data['abscal']
    print(f'  {band}: {len(ents)} entries, {len({e[0] for e in ents})} obs, {len(new_wn):,} dets; abscal med {np.median(fa):.4g}; '
          f'median wn {np.median(new_wn[good]) / 2 * 1e6:.1f} uK*rt(s); skipped {skipped} -> {out}')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--date', required=True, help='weekly run date, YYYYMMDD')
    ap.add_argument('--platforms', nargs='+', default=list(BANDS))
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    for p in a.platforms:
        print(p)
        for b in BANDS[p]:
            raw = f'{AGG_TMP}/{p}_{a.date}/noise_aggregation_{b}.h5'
            prod = f'{CUTS}/{p}_260702/aggregation/noise_aggregation_{b}_cmb.h5'
            if not os.path.exists(raw):
                print(f'  {b}: no {raw}')
                continue
            supplement(raw, prod, f'{CUTS}/{p}_260702/databases/iso_v4_{p}_260702.sqlite',
                       f'{WEEKLY}/cmb/{p}/noise_aggregation_{b}_cmb_{a.date}.h5', a.overwrite)
    return 0


if __name__ == '__main__':
    sys.exit(main())
