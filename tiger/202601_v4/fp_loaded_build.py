#!/usr/bin/env python3
"""Per detector and UTC day: was the detector loaded (in the dets axis of an init-layer preprocessing archive entry)?

Companion to sat_quality_reports.build_fp_dethours. That file only knows which detectors survived preprocessing,
so a detector with no detector-hours could have been loaded and cut every time, or never loaded at all (not
tuned/biased, no det_match assignment, no det_cal). The init archive stores each (obs, wafer slot, band) group
with the detectors get_meta returned: its dets axis length equals n_dets_loaded in loaded_dets_<p>.sqlite.
Reading those axis labels (readout ids) from every group gives the loaded set per day.

Writes longterm/<p>/fp_loaded.npz: per band, unique (template index, day) cells, indexed like fp_dethours.npz.
Only group attributes are read (no data), but there are ~350k groups over all platforms: run it in a job.

    fp_loaded_build.py --platforms satp1 satp2 satp3 --nproc 32
"""

import argparse
import json
import os
import sqlite3
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sat_quality_reports as Q  # noqa: E402

PRE = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/preprocessing'
# init-layer archives that hold 260702 groups: the main one, the 2026-11 update/temp one and the metadata-recovery runs
ARCHIVES = {'satp1': ['satp1_20260702_init', 'satp1_20261109_metarecover_init'],
            'satp2': ['satp2_20260702_init', 'satp2_20261111_metarecover_init'],
            'satp3': ['satp3_20260702_init', 'satp3_20260702_init_temp', 'satp3_20261109_metarecover_init']}
DAY = 86400


def dets_of(g):
    for s in json.loads(g.attrs['_axisman'])['schema']:
        if s.get('encoding') == 'axis' and s['args'][0] == 'dets':
            return s['args'][1]
    return []


def read_file(job):
    """(path, [(obs_id, band, dataset)]) -> {(band, day): set(readout ids)}, n groups read, n failed."""
    path, rows = job
    out, n, bad = {}, 0, 0
    try:
        h = h5py.File(path, 'r')
    except OSError:
        return out, 0, len(rows)
    with h:
        for obs_id, band, ds in rows:
            try:
                labels = dets_of(h[ds])
            except (KeyError, OSError, ValueError):
                bad += 1
                continue
            day = int(obs_id.split('_')[1]) // DAY
            out.setdefault((band, day), set()).update(labels)
            n += 1
    return out, n, bad


def build(p, nproc, root):
    t0 = time.time()
    jobs = []
    for d in ARCHIVES[p]:
        idx = f'{PRE}/{d}/process_archive.sqlite'
        if not os.path.exists(idx):
            continue
        con = sqlite3.connect(f'file:{idx}?mode=ro', uri=True)
        rows = con.execute('select files.name, map."obs:obs_id", map."dets:wafer.bandpass", map.dataset '
                           'from map join files on map.file_id = files.id').fetchall()
        by_file = {}
        for fn, o, b, ds in rows:
            by_file.setdefault(fn if fn.startswith('/') else f'{PRE}/{d}/{fn}', []).append((o, b, ds))
        jobs += list(by_file.items())
    merged, n_ok, n_bad = {}, 0, 0
    with Pool(nproc) as pool:
        for out, n, bad in pool.imap_unordered(read_file, jobs):
            n_ok += n
            n_bad += bad
            for k, v in out.items():
                merged.setdefault(k, set()).update(v)
    r2d = Q._readout_to_det(p)
    z = Q.fp_data(p)
    res, log = {}, []
    for b in Q.BANDS[p]:
        if f'{b}_det_id' not in z:
            continue
        tix = {k: i for i, k in enumerate(z[f'{b}_det_id'])}
        cells = set()
        n_lab = n_nomatch = 0
        for (band, day), labels in merged.items():
            if band != b:
                continue
            for r in labels:
                n_lab += 1
                det = r2d.get(r.encode(), b'').decode()
                i = tix.get(det)
                if i is None:
                    n_nomatch += 1
                else:
                    cells.add((i, day))
        c = np.array(sorted(cells), dtype=np.int32).reshape(-1, 2)
        res[f'{b}_load_det'], res[f'{b}_load_day'] = c[:, 0], c[:, 1]
        log.append(f'{b}: {len(c):,} (det, day) cells; {n_nomatch:,} of {n_lab:,} (day, readout) labels not on the template')
    dd = f'{root}/longterm/{p}'
    os.makedirs(dd, exist_ok=True)
    np.savez_compressed(f'{dd}/fp_loaded.npz', **res)
    print(f'{p}: {len(jobs)} archive files, {n_ok:,} groups read, {n_bad:,} unreadable ({time.time() - t0:.0f} s) -> {dd}/fp_loaded.npz\n  '
          + '\n  '.join(log), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--platforms', nargs='+', default=['satp1', 'satp2', 'satp3'])
    ap.add_argument('--nproc', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    ap.add_argument('--root', default=Q.LONGTERM_ROOT)
    a = ap.parse_args()
    for p in a.platforms:
        build(p, a.nproc, a.root)


if __name__ == '__main__':
    main()
