#!/usr/bin/env python3
"""Per LAT optics tube: per-detector detector-hours, loaded days and cut-step counts from a single-layer archive.

The LAT counterpart of sat_quality_reports.build_fp_dethours + fp_loaded_build.py + fp_cut_attribution.py, written
in the same npz layout so the SAT focal-plane renderers (fig_fp_map, fp_dethours_gif.py, fp_never_in_maps_plots.py)
can draw it. Every site-specific path and version comes from a YAML config (lat_fp_tiger_20261114.yaml,
nersc/lat_full_v1/lat_fp_full_v1.yaml). Inputs (read-only):
  - archive(s): each group's dets axis = loaded detectors; each saved step's `valid` RangesMatrix = detectors
    alive when that step ran (the cut cascade). `steps` lists the saved steps in pipeline order.
  - noise aggregation (track_cuts_and_stats --aggregate-noise T): the detectors that survived, per (obs, wafer)
    group (with a `valid` array, only the valid entries count).
  - stats DB (groups with total_samples > 0: CMB observing seconds), obsdb (durations), the context's det_match
    and focal_plane manifests.
Writes <out>/<tube>_fp.npz per tube.

    lat_fp_build.py --config CFG --check-steps 20      # sample groups: archive step counts vs the stats-DB cascade
    lat_fp_build.py --config CFG --nproc 32            # the build (a job: ~4 min on 32 CPUs for 75k groups)
"""

import argparse
import os
import sqlite3
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np
import pandas as pd
import yaml

import json  # noqa: E402


def dets_of(g):
    """Labels of the dets axis of an archive group (its _axisman schema): the detectors get_meta loaded."""
    for x in json.loads(g.attrs['_axisman'])['schema']:
        if x.get('encoding') == 'axis' and x['args'][0] == 'dets':
            return x['args'][1]
    return []


def alive(g):
    """A step's `valid` RangesMatrix -> bool per detector (any interval = alive when the step ran)."""
    e = g['valid']['ends'][()]
    return np.diff(np.concatenate([[0], e])) > 0

DAY = 86400
CFG = {}         # the YAML config (set in main before the pool forks)
RIDX = {}        # band -> {readout id: global template index}; set before the pool forks
REASONS, RIX = [], {}


def load_config(path):
    c = yaml.safe_load(open(path))
    expand = lambda v: os.path.expandvars(os.path.expanduser(v)) if isinstance(v, str) else v  # noqa: E731
    for k in ('archives', 'aggregation', 'stats_db', 'obsdb', 'manifests', 'out'):
        c[k] = [expand(x) for x in c[k]] if isinstance(c.get(k), list) else expand(c.get(k))
    for k, v in (c.get('site') or {}).items():
        c['site'][k] = [expand(x) for x in v] if isinstance(v, list) else expand(v)
    for k in ('archives', 'aggregation', 'stats_db', 'obsdb', 'manifests', 'det_match', 'focal_plane', 'steps', 'cut_after', 'out'):
        if k not in c:
            raise SystemExit(f'{path}: missing {k}')
    c['archives'] = c['archives'] if isinstance(c['archives'], list) else [c['archives']]
    c.setdefault('bands', ['f090', 'f150', 'f220', 'f280'])
    labels = []
    for st in c['steps'][:-1]:
        lab = c['cut_after'].get(st, 'other')
        if lab not in labels:
            labels.append(lab)
    c['reasons'] = ['kept'] + labels + [x for x in ('other', 'group lost after preprocessing') if x not in labels]
    return c


def positions():
    """det_id -> (tube, ufm, xi, eta) [rad]; time-ordered focal_plane entries, later wins ('fake' skipped)."""
    pos = {}
    with h5py.File(f"{CFG['manifests']}/focal_plane/{CFG['focal_plane']}/focal_plane.h5", 'r') as h:
        for t in sorted((k for k in h if k.replace('.', '').isdigit()), key=float):
            def visit(name, o):
                if isinstance(o, h5py.Dataset) and name.endswith('/focal_plane'):
                    tube, ufm = name.split('/')[-3:-1]
                    a = o[()]
                    ok = np.isfinite(a['xi']) & np.isfinite(a['eta'])
                    for d, x, e in zip(a['dets:det_id'][ok], a['xi'][ok], a['eta'][ok]):
                        pos[d.decode()] = (tube, f'ufm_{ufm}', float(x), float(e))
            h[t].visititems(visit)
    return pos


def readout_to_det():
    """readout_id -> det_id from the context's det_match (other versions only fill readout ids it lacks)."""
    dm = f"{CFG['manifests']}/det_match"
    files = sorted((f'{dm}/{d}/assignment.h5' for d in os.listdir(dm) if os.path.exists(f'{dm}/{d}/assignment.h5')),
                   key=lambda f: f"/{CFG['det_match']}/" in f)
    m = {}
    for f in files:
        with h5py.File(f, 'r') as h:
            def visit(name, o):
                if isinstance(o, h5py.Dataset) and o.dtype.names and 'dets:readout_id' in o.dtype.names:
                    a = o[()]
                    m.update((r.decode(), d.decode()) for r, d in zip(a['dets:readout_id'], a['dets:det_id']) if d != b'NO_MATCH')
            h.visititems(visit)
    return m


def classify(g):
    labels = dets_of(g)
    why = np.full(len(labels), '', dtype=object)
    prev = None
    for st in CFG['steps']:
        if st not in g or 'valid' not in g[st]:
            continue
        a = alive(g[st])
        if prev is not None:
            why[prev[1] & ~a & (why == '')] = CFG['cut_after'].get(prev[0], 'other')
        prev = (st, a)
    why[why == ''] = 'END'
    return labels, why


def read_file(job):
    path, rows = job
    out, bad, off = [], 0, 0
    try:
        h = h5py.File(path, 'r')
    except OSError:
        return out, len(rows), 0
    with h:
        for o, w, b, ds in rows:
            try:
                labels, why = classify(h[ds])
            except (KeyError, OSError, ValueError):
                bad += 1
                continue
            idx = np.array([RIDX[b].get(x, -1) for x in labels], np.int32)
            off += int((idx < 0).sum())
            ok = idx >= 0
            code = np.array([255 if y == 'END' else RIX[y] for y in why[ok]], np.uint8)
            out.append((o, w, b, idx[ok], code))
    return out, bad, off


def archive_rows():
    """{data file: [(obs_id, wafer slot, band, dataset)]} over the configured archive index(es)."""
    by_file = {}
    for idx in CFG['archives']:
        d = os.path.dirname(idx)
        con = sqlite3.connect(f'file:{idx}?mode=ro', uri=True)
        for fn, o, w, b, ds in con.execute('select files.name, map."obs:obs_id", map."dets:wafer_slot", map."dets:wafer.bandpass", '
                                           'map.dataset from map join files on map.file_id = files.id'):
            by_file.setdefault(fn if fn.startswith('/') else f'{d}/{fn}', []).append((o, w, b, ds))
    return by_file


def tube_of(obs_id):
    return obs_id.split('_')[2][3:]                # obs_<ctime>_lat<tube>_<flags>


def check_steps(n):
    """Alive detectors per configured step for n sample groups, next to the stats-DB cascade and the aggregation."""
    by_file = archive_rows()
    rows = [r for f, rs in by_file.items() for r in ((f,) + x for x in rs)]
    rng = np.random.default_rng(0)
    sc = sqlite3.connect(f"file:{CFG['stats_db']}?mode=ro", uri=True)
    cols = [r[1] for r in sc.execute('pragma table_info(obs)')]
    casc = sorted((int(c.split('_')[1]), c) for c in cols if c.startswith('det_') and c.endswith('_ndets'))
    bad = 0
    for k in rng.choice(len(rows), min(n, len(rows)), replace=False):
        f, o, w, b, ds = rows[k]
        with h5py.File(f, 'r') as h:
            g = h[ds]
            n_alive = [(st, int(alive(g[st]).sum())) for st in CFG['steps'] if st in g and 'valid' in g[st]]
            extra = sorted(st for st in g if isinstance(g[st], h5py.Group) and 'valid' in g[st] and st not in CFG['steps'])
            nload = len(dets_of(g))
        r = sc.execute('select * from obs where obs_id=? and wafer=? and band=?', (o, w, b)).fetchone()
        dd = dict(zip(cols, r)) if r else {}
        cv = [dd.get(c) for _, c in casc]
        mono = all(n_alive[i][1] >= n_alive[i + 1][1] for i in range(len(n_alive) - 1))
        final = cv[-1] if cv and cv[-1] is not None else None
        ok = mono and (final is None or final == n_alive[-1][1])
        bad += not ok
        print(f'{o} {w} {b}: loaded {nload}; ' + ' > '.join(f'{st} {a}' for st, a in n_alive)
              + f' | stats DB final {final}' + ('' if ok else '   <-- MISMATCH') + (f' | saved steps not in config: {extra}' if extra else ''))
        if cv:
            print('    stats cascade: ' + ', '.join(f'{c[len("det_"):-len("_ndets")]}={v}' for (_, c), v in zip(casc, cv) if v is not None))
    print(f'{bad} of {min(n, len(rows))} sample groups disagree (non-monotonic, or last configured step != stats-DB final count)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True, help='YAML with archives, aggregation, stats_db, obsdb, manifests, det_match, '
                                                     'focal_plane, steps, cut_after, out')
    ap.add_argument('--nproc', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    ap.add_argument('--out', default=None, help='override the config out')
    ap.add_argument('--max-files', type=int, default=0, help='read only N archive files (smoke test)')
    ap.add_argument('--check-steps', type=int, default=0, metavar='N', help='only compare N sample groups with the stats DB')
    a = ap.parse_args()
    CFG.update(load_config(a.config))
    REASONS[:] = CFG['reasons']
    RIX.clear()
    RIX.update({r: i for i, r in enumerate(REASONS)})
    if a.check_steps:
        check_steps(a.check_steps)
        return
    out_dir = a.out or CFG['out']
    t0 = time.time()
    pos, r2d = positions(), readout_to_det()
    bands = CFG['bands']
    tmpl = {b: sorted(d for d in pos if f'_{b}_' in d) for b in bands}
    tix = {b: {d: i for i, d in enumerate(tmpl[b])} for b in bands}
    for b in bands:
        RIDX[b] = {r: tix[b][d] for r, d in r2d.items() if d in tix[b]}
    print(f'{len(pos):,} focal-plane dets; template ' + ', '.join(f'{b} {len(tmpl[b]):,}' for b in bands)
          + f'; {len(r2d):,} readout ids matched', flush=True)
    jobs = list(archive_rows().items())
    jobs = jobs[:a.max_files] if a.max_files else jobs
    groups, n_bad, off = [], 0, 0
    with Pool(a.nproc) as pool:
        for out, bad, o in pool.imap_unordered(read_file, jobs):
            groups += out
            n_bad, off = n_bad + bad, off + o
    print(f'{len(groups):,} archive groups read, {n_bad:,} unreadable, {off:,} loaded labels off the template '
          f'({time.time() - t0:.0f} s)', flush=True)
    kept = {}                                  # survivors per group from the aggregation
    for b in bands:
        f = CFG['aggregation'].format(band=b)
        if not os.path.exists(f):
            continue
        with h5py.File(f, 'r') as h:
            oid, ows = h['obs_ids'][:].astype(str), h['obs_wafers'][:].astype(str)
            s, e = h['obs_starts'][:], h['obs_ends'][:]
            rid = h['det_ids'][:]
            valid = h['valid'][:] if 'valid' in h else None
        for k in range(len(oid)):
            if e[k] > s[k]:
                r = rid[s[k]:e[k]] if valid is None else rid[s[k]:e[k]][valid[s[k]:e[k]]]
                kept[(oid[k], ows[k], b)] = np.array([RIDX[b].get(x.decode(), -1) for x in r], np.int32)
    oc = sqlite3.connect(f"file:{CFG['obsdb']}?mode=ro", uri=True)
    dur = dict(oc.execute('select obs_id, duration from obs'))
    sc = sqlite3.connect(f"file:{CFG['stats_db']}?mode=ro", uri=True)
    st = pd.read_sql_query('select obs_id, wafer, band, timestamp from obs where total_samples > 0', sc)
    st['dur'] = st['obs_id'].map(dur)
    st = st.dropna(subset=['dur'])
    st['day'] = (st['timestamp'] // DAY).astype(np.int32)
    st['tube'] = st['obs_id'].map(tube_of)
    os.makedirs(out_dir, exist_ok=True)
    tubes = sorted({tube_of(g[0]) for g in groups})
    for tube in tubes:
        res = {'reasons': np.array(REASONS), 'tube': tube}
        gt = [g for g in groups if tube_of(g[0]) == tube]
        for b in bands:
            gb = [g for g in gt if g[2] == b]
            if not gb:
                continue
            seen = {pos[tmpl[b][i]][1] for g in gb for i in np.unique(g[3])}
            t_idx = np.array([i for i, d in enumerate(tmpl[b]) if pos[d][0] == tube and pos[d][1] in seen], np.int64)
            loc = np.full(len(tmpl[b]), -1, np.int64)
            loc[t_idx] = np.arange(len(t_idx))
            n = len(t_idx)
            cnt = np.zeros((n, len(REASONS)), np.int64)
            ld, kc = set(), {}
            for o, w, _, idx, code in gb:
                day = int(o.split('_')[1]) // DAY
                li = loc[idx]
                okm = li >= 0
                li, code = li[okm], code[okm].astype(np.int64)
                ks = kept.get((o, w, b))
                end = code == 255
                if ks is None:
                    code[end] = RIX['group lost after preprocessing']
                else:
                    kin = np.isin(idx[okm], ks)
                    code[end & kin] = RIX['kept']
                    code[end & ~kin] = RIX['other']
                np.add.at(cnt, (li, code), 1)
                ld.update((int(i), day) for i in li)
                d_s = dur.get(o)
                if d_s:
                    for i in li[code == RIX['kept']]:
                        kc[(int(i), day)] = kc.get((int(i), day), 0.0) + d_s
            L = np.array(sorted(ld), np.int64).reshape(-1, 2)
            K = np.array(sorted(kc), np.int64).reshape(-1, 2)
            ufm = np.array([pos[tmpl[b][i]][1] for i in t_idx])
            stb = st[(st['tube'] == tube) & (st['band'] == b)]
            od = stb.groupby('obs_id').agg(day=('day', 'first'), dur=('dur', 'max')).groupby('day')['dur'].sum()
            ud = pd.DataFrame(dict(u=ufm[K[:, 0]], d=K[:, 1])).drop_duplicates() if len(K) else pd.DataFrame(dict(u=[], d=[]))
            res.update({f'{b}_det_id': np.array([tmpl[b][i] for i in t_idx]), f'{b}_ufm': ufm,
                        f'{b}_xi': np.array([pos[tmpl[b][i]][2] for i in t_idx], np.float32),
                        f'{b}_eta': np.array([pos[tmpl[b][i]][3] for i in t_idx], np.float32),
                        f'{b}_cell_det': K[:, 0].astype(np.int32), f'{b}_cell_day': K[:, 1].astype(np.int32),
                        f'{b}_cell_s': np.array([kc[tuple(k)] for k in K], np.float32),
                        f'{b}_obs_day': od.index.to_numpy(np.int32), f'{b}_obs_s': od.to_numpy(np.float64),
                        f'{b}_ufm_day_u': ud['u'].to_numpy().astype(str), f'{b}_ufm_day_d': ud['d'].to_numpy(np.int32),
                        f'{b}_load_det': L[:, 0].astype(np.int32), f'{b}_load_day': L[:, 1].astype(np.int32),
                        f'{b}_counts': cnt})
            print(f'  {tube} {b}: {len(gb):,} groups, {n:,} template dets on {len(seen)} UFMs, '
                  + ', '.join(f'{r} {int(x):,}' for r, x in zip(REASONS, cnt.sum(0)) if x), flush=True)
        np.savez_compressed(f'{out_dir}/{tube}_fp.npz', **res)
    print(f'-> {out_dir}/<tube>_fp.npz for {", ".join(tubes)} ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
