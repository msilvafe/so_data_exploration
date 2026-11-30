#!/usr/bin/env python3
"""APEX PWV with no repeated queries to ESO.

Reads, in order of preference:
  1. SO's tracked archive, filled incrementally by sotodlib.io.ancil (one h5 per 2e6 s block):
       /scratch/gpfs/SIMONSOBS/so/tracked/metadata/ancil/pwv-apex/apex_pwv_<block>.h5
  2. a local cache in the same format for anything the tracked archive does not have yet:
       /scratch/gpfs/SIMONSOBS/sat-iso/v4/ancil/pwv-apex/apex_pwv_<block>.h5
     with a ledger (fetched.json) of every time range already requested from ESO.

ESO is contacted only when allow_fetch=True, only for the part of the requested range that
neither source covers and the ledger has not already requested, and with one request per
gap (sotodlib.io.ancil.apex.get_apex). A gap that ESO answered with no data is still
recorded, so it is not asked for again. Compute nodes have no internet; fetch from a login
node if at all. The tracked archive is normally current to within ~6 h, so in practice
nothing is fetched.

    t, pwv = load(t0, t1)                    # raw APEX PWV [mm], sorted, finite, 0 < pwv < 99
    t, pwv = load(t0, t1, allow_fetch=True)  # also fill the tail beyond the tracked archive
    python3 apex_pwv_archive.py --status     # coverage of both sources and the ledger
"""

import argparse
import datetime as dt
import glob
import json
import os
import time

import h5py
import numpy as np

TRACKED = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata/ancil/pwv-apex'
LOCAL = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/ancil/pwv-apex'
LEDGER = f'{LOCAL}/fetched.json'
BLOCK = 2_000_000
MAX_GAP = 40 * 86400          # one ESO request covers at most this much (get_apex row limit ~52 days)
MIN_AGE = 1800                # never ask for the last 30 min (not yet published)


def _blocks(t0, t1):
    return range(int(t0 // BLOCK) * BLOCK, int(t1) + 1, BLOCK)


def _read_dir(d, t0, t1):
    ts, ps = [], []
    for b in _blocks(t0, t1):
        f = f'{d}/apex_pwv_{b}.h5'
        if os.path.exists(f):
            with h5py.File(f, 'r') as h:
                x = h['apex_pwv'][:]
            ts.append(np.asarray(x['timestamp'], float)); ps.append(np.asarray(x['pwv'], float))
    if not ts:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(ts), np.concatenate(ps)


def _tracked_end():
    fs = sorted(glob.glob(f'{TRACKED}/apex_pwv_*.h5'))
    if not fs:
        return 0.0
    with h5py.File(fs[-1], 'r') as h:
        return float(h['apex_pwv']['timestamp'].max())


def _ledger():
    return json.load(open(LEDGER)) if os.path.exists(LEDGER) else {'fetched': []}


def _uncovered(a, b, ranges):
    """Parts of [a, b) not inside any of ranges."""
    out, cur = [], a
    for lo, hi in sorted((r[0], r[1]) for r in ranges):
        if hi <= cur or lo >= b:
            continue
        if lo > cur:
            out.append((cur, min(lo, b)))
        cur = max(cur, hi)
        if cur >= b:
            break
    if cur < b:
        out.append((cur, b))
    return [(lo, hi) for lo, hi in out if hi - lo > 60]


def _store(t, p):
    os.makedirs(LOCAL, exist_ok=True)
    for b in _blocks(t.min(), t.max()):
        sel = (t >= b) & (t < b + BLOCK)
        if not sel.any():
            continue
        f = f'{LOCAL}/apex_pwv_{b}.h5'
        ot, op = _read_dir(LOCAL, b, b) if os.path.exists(f) else (np.zeros(0), np.zeros(0))
        tt, pp = np.concatenate([ot, t[sel]]), np.concatenate([op, p[sel]])
        tt, i = np.unique(tt, return_index=True)
        rec = np.zeros(len(tt), dtype=[('timestamp', 'f8'), ('pwv', 'f8')])
        rec['timestamp'], rec['pwv'] = tt, pp[i]
        tmp = f + '.tmp'
        with h5py.File(tmp, 'w') as h:
            h.create_dataset('apex_pwv', data=rec)
        os.replace(tmp, f)


def fetch_missing(t0, t1, verbose=True):
    """Request from ESO only what neither archive covers and was never requested before."""
    from sotodlib.io.ancil.apex import get_apex
    t1 = min(t1, time.time() - MIN_AGE)
    led = _ledger()
    have = [(0.0, _tracked_end())] + [(r[0], r[1]) for r in led['fetched']]
    n = 0
    for a, b in _uncovered(t0, t1, have):
        while a < b:
            c = min(b, a + MAX_GAP)
            rs = get_apex(a, c)
            n += 1
            t = np.asarray(rs['timestamp'], float)
            p = np.asarray(rs['pwv'], float)
            ok = np.isfinite(p)
            if ok.any():
                _store(t[ok], p[ok])
            led['fetched'].append([a, c, time.time(), int(ok.sum())])
            if verbose:
                print(f'ESO request {n}: {_iso(a)} .. {_iso(c)} -> {int(ok.sum())} samples')
            a = c
    if n:
        os.makedirs(LOCAL, exist_ok=True)
        json.dump(led, open(LEDGER, 'w'), indent=1)
    return n


def load(t0, t1, allow_fetch=False):
    if allow_fetch:
        fetch_missing(t0, t1)
    ta, pa = _read_dir(TRACKED, t0, t1)
    tb, pb = _read_dir(LOCAL, t0, t1)
    t, p = np.concatenate([ta, tb]), np.concatenate([pa, pb])
    t, i = np.unique(t, return_index=True)       # tracked first, so it wins on duplicates
    p = p[i]
    ok = np.isfinite(p) & (p > 0) & (p < 99) & (t >= t0 - 3600) & (t < t1 + 3600)
    return t[ok], p[ok]


def _iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--fetch', nargs=2, metavar=('START', 'STOP'), help='YYYY-MM-DD; fill gaps from ESO (login node)')
    a = ap.parse_args()
    if a.fetch:
        f = lambda s: dt.datetime.strptime(s, '%Y-%m-%d').replace(tzinfo=dt.timezone.utc).timestamp()
        print(fetch_missing(f(a.fetch[0]), f(a.fetch[1])), 'ESO requests')
    fs = sorted(glob.glob(f'{TRACKED}/apex_pwv_*.h5'))
    print(f'tracked: {len(fs)} blocks, data to {_iso(_tracked_end())}')
    print(f'local cache: {len(glob.glob(f"{LOCAL}/apex_pwv_*.h5"))} blocks; ledger: {len(_ledger()["fetched"])} requests ever made')
