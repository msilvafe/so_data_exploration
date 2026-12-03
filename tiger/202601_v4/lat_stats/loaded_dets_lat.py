"""Count the detectors get_meta loads per (obs_id, wafer_slot, band) for the LAT.

Writes the same `loaded` table the SAT v4 runs have in loaded_dets_<tel>.sqlite,
which the preprocessing-retention and detector-hours figures use as their
denominator:

    obs_id, wafer, band, timestamp, duration, n_samples,
    n_dets_loaded    detectors get_meta returns (after det_cal/det_match trims)
    n_dets_det_info  detectors in det_info alone (before those trims)
    source           'get_meta', or 'get_meta_ignore_missing' when get_meta
                     raised (e.g. no abscal/relcal record) and was retried with
                     ignore_missing=True

Usage (under srun, one rank per task):
    python loaded_dets_lat.py --context CTX --obs-list LIST --db-path OUT.sqlite --nprocs N
"""
import argparse
import sqlite3
import traceback

import numpy as np
from sotodlib import core
from sotodlib.utils.procs_pool import get_exec_env

BANDS = ('f030', 'f040', 'f090', 'f150', 'f220', 'f280')


_CTX = {}


def count_obs(context, obs_id):
    if context not in _CTX:
        _CTX[context] = core.Context(context)
    ctx = _CTX[context]
    obs = ctx.obsdb.get(obs_id)
    rec = dict(timestamp=float(obs['timestamp']), duration=float(obs['duration']),
               n_samples=int(obs['n_samples']))

    def counts(di):
        out = {}
        slot = np.asarray(di['wafer_slot'])
        band = np.asarray(di['wafer.bandpass'])
        for s in np.unique(slot):
            for b in BANDS:
                n = int(np.sum((slot == s) & (band == b)))
                if n:
                    out[(str(s), b)] = n
        return out

    info = counts(ctx.get_det_info(obs_id))
    try:
        meta = ctx.get_meta(obs_id)
        source = 'get_meta'
    except Exception:
        meta = ctx.get_meta(obs_id, ignore_missing=True)
        source = 'get_meta_ignore_missing'
    loaded = counts(meta.det_info)
    rows = []
    for key in sorted(set(info) | set(loaded)):
        rows.append((obs_id, key[0], key[1], rec['timestamp'], rec['duration'], rec['n_samples'],
                     loaded.get(key, 0), info.get(key, 0), source))
    return rows


def safe_count(context, obs_id):
    try:
        return obs_id, count_obs(context, obs_id), None
    except Exception:
        return obs_id, [], traceback.format_exc()[-2000:]


def _main(executor, as_completed_callable, args):
    obs_ids = [l.strip() for l in open(args.obs_list) if l.strip()]
    con = sqlite3.connect(args.db_path)
    con.execute("""CREATE TABLE IF NOT EXISTS loaded (
            obs_id TEXT, wafer TEXT, band TEXT,
            timestamp REAL, duration REAL, n_samples INTEGER,
            n_dets_loaded INTEGER, n_dets_det_info INTEGER,
            source TEXT,
            PRIMARY KEY (obs_id, wafer, band))""")
    con.execute('CREATE TABLE IF NOT EXISTS obs_errors (obs_id TEXT PRIMARY KEY, error TEXT)')
    con.execute('CREATE INDEX IF NOT EXISTS idx_loaded_ts ON loaded(timestamp)')
    done = {r[0] for r in con.execute('SELECT DISTINCT obs_id FROM loaded')}
    todo = [o for o in obs_ids if o not in done]
    print(f'{len(obs_ids)} obs in list, {len(done)} already done, {len(todo)} to run', flush=True)

    futures = [executor.submit(safe_count, args.context, o) for o in todo]
    n = 0
    for fut in as_completed_callable(futures):
        obs_id, rows, err = fut.result()
        if err:
            con.execute('INSERT OR REPLACE INTO obs_errors VALUES (?, ?)', (obs_id, err))
        else:
            con.executemany('INSERT OR REPLACE INTO loaded VALUES (?,?,?,?,?,?,?,?,?)', rows)
            con.execute('DELETE FROM obs_errors WHERE obs_id = ?', (obs_id,))   # an earlier failure, now fixed
        n += 1
        if n % 200 == 0:
            con.commit()
            print(f'{n}/{len(todo)} done', flush=True)
    con.commit()
    nerr = con.execute('SELECT COUNT(*) FROM obs_errors').fetchone()[0]
    nrow = con.execute('SELECT COUNT(*) FROM loaded').fetchone()[0]
    print(f'finished: {nrow} group rows, {nerr} obs with errors', flush=True)
    if hasattr(executor, 'shutdown'):
        executor.shutdown(wait=True)


def main():
    ap = argparse.ArgumentParser(description='Count get_meta-loaded detectors per LAT group')
    ap.add_argument('--context', required=True)
    ap.add_argument('--obs-list', required=True)
    ap.add_argument('--db-path', required=True)
    ap.add_argument('--nprocs', type=int, default=1)
    args = ap.parse_args()
    rank, executor, as_completed_callable = get_exec_env(args.nprocs)
    if rank == 0:
        _main(executor, as_completed_callable, args)


if __name__ == '__main__':
    main()
