#!/usr/bin/env python3
"""Read-only queries for the weekly review agent (the only command it may run).

    qr_query.py dbs                                  list the database aliases
    qr_query.py schema <alias> [table]               tables / columns
    qr_query.py sql <alias> "SELECT ..." [--limit N] run one SELECT (opened mode=ro)
    qr_query.py pwv <YYYY-MM-DD> <YYYY-MM-DD>        APEX PWV percentiles (archive only, never ESO)
    qr_query.py attrition <platform> [--since YYYY-MM-DD] [--wafer wsN] [--band fNNN]
                                                     loss reasons from the preprocessing logs

Every database is opened read-only (SQLite URI mode=ro) and only a single SELECT/WITH
statement is accepted, so nothing here can change data. Output is capped (default 200 rows).
"""

import csv
import datetime as dt
import os
import re
import sqlite3
import sys

CUTS = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/cuts_stats'
PRE = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/preprocessing'
META = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata'
INIT = {'satp1': 'satp1_20260702_init', 'satp2': 'satp2_20260702_init', 'satp3': 'satp3_20260702_init_temp'}
PROC = {'satp1': 'satp1_20260702_proc', 'satp2': 'satp2_20260702_proc', 'satp3': 'satp3_20260702_proc_temp'}


def aliases():
    a = {}
    for p in ('satp1', 'satp2', 'satp3'):
        a[f'stats_{p}'] = f'{CUTS}/{p}_260702/databases/iso_v4_{p}_260702.sqlite'
        a[f'loaded_{p}'] = f'{CUTS}/{p}_260702/databases/loaded_dets_{p}.sqlite'
        a[f'obsdb_{p}'] = f'{META}/{p}/{p}_obsdb_240911m_local.sqlite'
        a[f'obsfiledb_{p}'] = f'{META}/{p}/{p}_obsfiledb_local.sqlite'
        a[f'init_{p}'] = f'{PRE}/{INIT[p]}/process_archive.sqlite'
        a[f'proc_{p}'] = f'{PRE}/{PROC[p]}/process_archive.sqlite'
    return a


def ro(path):
    return sqlite3.connect(f'file:{path}?mode=ro', uri=True)


def main(argv):
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    cmd, args = argv[0], argv[1:]
    A = aliases()
    if cmd == 'dbs':
        for k, v in A.items():
            print(f'{k:16s} {v}{"" if os.path.exists(v) else "  (missing)"}')
        return 0
    if cmd == 'schema':
        con = ro(A[args[0]])
        if len(args) == 1:
            for (n,) in con.execute("select name from sqlite_master where type='table'"):
                print(n)
        else:
            print(', '.join(r[1] for r in con.execute(f'pragma table_info("{args[1]}")')))
        return 0
    if cmd == 'sql':
        alias, q = args[0], args[1]
        limit = int(args[args.index('--limit') + 1]) if '--limit' in args else 200
        qs = q.strip().rstrip(';')
        if ';' in qs or not re.match(r'(?is)^\s*(select|with)\b', qs) or re.search(
                r'(?i)\b(insert|update|delete|drop|alter|create|replace|attach|pragma|vacuum)\b', qs):
            print('refused: only a single SELECT / WITH statement is allowed')
            return 2
        con = ro(A[alias])
        cur = con.execute(qs)
        cols = [d[0] for d in cur.description]
        w = csv.writer(sys.stdout)
        w.writerow(cols)
        n = 0
        for row in cur:
            if n >= limit:
                print(f'... (truncated at {limit} rows; use --limit or aggregate in SQL)')
                break
            w.writerow(row)
            n += 1
        return 0
    if cmd == 'pwv':
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import numpy as np
        import apex_pwv_archive as A2
        t0, t1 = (dt.datetime.strptime(x, '%Y-%m-%d').replace(tzinfo=dt.timezone.utc).timestamp() for x in args[:2])
        t, p = A2.load(t0, t1)
        sel = (t >= t0) & (t < t1)
        p = p[sel]
        if not len(p):
            print('no PWV in range')
            return 0
        q = np.percentile(p, [5, 25, 50, 75, 95])
        print(f'n={len(p)} p05={q[0]:.2f} p25={q[1]:.2f} median={q[2]:.2f} p75={q[3]:.2f} p95={q[4]:.2f} '
              f'frac>2mm={np.mean(p > 2):.2f} frac>3mm={np.mean(p > 3):.2f} frac>4mm={np.mean(p > 4):.2f}')
        return 0
    if cmd == 'attrition':
        p = args[0]
        since = dt.datetime.strptime(args[args.index('--since') + 1], '%Y-%m-%d').replace(tzinfo=dt.timezone.utc).timestamp() \
            if '--since' in args else 0
        wf = args[args.index('--wafer') + 1] if '--wafer' in args else None
        bd = args[args.index('--band') + 1] if '--band' in args else None
        f = f'{CUTS}/{p}_260702/analysis/preprocessing_attrition_{p}_260702.csv'
        import collections
        c = collections.Counter()
        for r in csv.DictReader(open(f)):
            if int(r['obs_id'].split('_')[1]) < since or (wf and r['wafer'] != wf) or (bd and r['band'] != bd):
                continue
            c[(r['lost_stage'], r['reason'][:90])] += 1
        for (stage, reason), n in c.most_common(40):
            print(f'{n:7d}  {stage:14s} {reason}')
        return 0
    print(__doc__)
    return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
