"""Numbers for the LAT lat_20261114 data-summary Confluence page.

Light sqlite reads only (stats DB, obsdb, process archive) + errlog text.
Definitions follow the Oct 2026 SAT Data Summary, adapted to the LAT:
  * an LAT obs_id is one optics tube, so "scan" = tube-obs clustered by start time
  * designed detectors per band = 860 x UFMs (MF 12 -> 10,320; UHF 6 -> 5,160)
"""
import sqlite3, re, json, collections, datetime as dt
import numpy as np

DB = '/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/lat_20261114/databases/cuts_stats_lat_20261114.sqlite'
ODB = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata/lat/lat_obsdb_240911m_local.sqlite'
OBSLIST = '/home/ms3067/repos/iso-lat/quack/preprocessing/obslist_20261114.txt'
ERRLOG = '/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/preprocessing/lat_20261114/errlog.txt'

FS = 200.0
NDES = {'f090': 10320, 'f150': 10320, 'f220': 5160, 'f280': 5160}
FLAV = {'mf': ['f090', 'f150'], 'uhf': ['f220', 'f280']}
BANDS = ['f090', 'f150', 'f220', 'f280']
T0 = dt.datetime(2025, 1, 30, tzinfo=dt.timezone.utc).timestamp()
T1 = dt.datetime(2025, 12, 13, tzinfo=dt.timezone.utc).timestamp()
TPOST = dt.datetime(2025, 9, 1, tzinfo=dt.timezone.utc).timestamp()   # abscal alignment2 start
ERAS = {'all': (T0, T1), 'pre': (T0, TPOST), 'post': (TPOST, T1)}
WEEK = 7 * 86400.0
NET_BENCH = {  # V3r6 LAT sensitivity.txt, Detector / Array NET_CMB [uK rt s]
    'f090': dict(base=361.0, goal=254.2, abase=4.62, agoal=3.13),
    'f150': dict(base=352.4, goal=278.4, abase=4.15, agoal=3.08),
    'f220': dict(base=724.4, goal=614.7, abase=12.28, agoal=9.78),
    'f280': dict(base=1804.0, goal=1563.5, abase=30.00, agoal=24.32),
}
FSKY, OBS_EFF = 0.4, 0.2


def depth(net, yld, n):
    W = n * yld * OBS_EFF * WEEK / net ** 2
    return np.sqrt(8 * np.pi * FSKY / W) * (10800 / np.pi)


def era_of(t):
    return 'pre' if t < TPOST else 'post'


out = {}
# ---------------- obsdb: selection, expected groups, scans ----------------
ids = [l.strip() for l in open(OBSLIST) if l.strip()]
odb = sqlite3.connect(f'file:{ODB}?mode=ro', uri=True)
info = {}
for r in odb.execute('select obs_id,start_time,stop_time,tube_flavor,wafer_slots_list from obs'):
    info[r[0]] = r[1:]
ids = [o for o in ids if o in info]
# scans: cluster tube-obs whose start times are within 5 min of the cluster's first start
order = sorted(ids, key=lambda o: info[o][0])
scan_of, sc, s0 = {}, -1, -1e18
for o in order:
    if info[o][0] - s0 > 300:
        sc += 1; s0 = info[o][0]
    scan_of[o] = sc
out['n_scans'] = sc + 1

expected = collections.Counter()  # (era, band)
for o in ids:
    st, sp, fl, ws = info[o]
    e = era_of(st)
    for b in FLAV[fl]:
        n = len([w for w in ws.split(',') if w.strip()])
        expected[(e, b)] += n
        expected[('all', b)] += n

cov = {}
for era, (a, b) in ERAS.items():
    sel = [o for o in ids if a <= info[o][0] < b]
    iv = sorted((info[o][0], info[o][1]) for o in sel)
    tot, cs, ce = 0.0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None: tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None: tot += ce - cs
    cal = b - a
    cov[era] = dict(tube_obs=len(sel), tube_hours=sum(info[o][1] - info[o][0] for o in sel) / 3600,
                    scans=len({scan_of[o] for o in sel}),
                    acquired_h=tot / 3600, weeks=cal / WEEK, acquired_weeks=tot / WEEK,
                    duty=100 * tot / cal,
                    mf_tube_obs=sum(info[o][2] == 'mf' for o in sel),
                    uhf_tube_obs=sum(info[o][2] == 'uhf' for o in sel))
out['coverage'] = cov

# ---------------- stats DB ----------------
con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
cols = [r[1] for r in con.execute('PRAGMA table_info(obs)')]
detcols = sorted(((int(m.group(1)), c) for c in cols for m in [re.match(r'^det_(\d+)_(.+)_ndets$', c)] if m))
names = {}
for k, c in detcols:
    nm = re.match(r'^det_\d+_(.+)_ndets$', c).group(1)
    names[c] = nm
# disambiguate repeated step names by pipeline position
names['det_18_jumps_ndets'] = 'jumps (2pi)'
names['det_21_jumps_ndets'] = 'jumps (slow)'
names['det_27_calibrate_ndets'] = 'calibrate (phase to pW)'
names['det_31_calibrate_ndets'] = 'calibrate (abscal_cmb)'
names['det_32_calibrate_ndets'] = 'calibrate (relcal, missing_factor)'
FIN = detcols[-1][1]
FLAGS = ['smurfgaps', 'acu_drops', 'turnaround_flags', 'source_flags', 'jumps_2pi', 'jumps_slow', 'glitches']
q = ('select obs_id,wafer,band,success,total_samples,' + ','.join(c for _, c in detcols) + ','
     + ','.join(FLAGS) + ',noise_T_white_noise_q50,noise_T_array_noise,noise_T_n_array_noise from obs')
rows = []
for r in con.execute(q):
    o, w, b, succ, ts = r[:5]
    if o not in info: continue
    nd = np.array([x if x is not None else np.nan for x in r[5:5 + len(detcols)]], float)
    fl = np.array([x or 0 for x in r[5 + len(detcols):5 + len(detcols) + len(FLAGS)]], float)
    wn, an, nan_ = r[-3:]
    rows.append(dict(o=o, w=w, b=b, ok=bool(succ) and (ts or 0) > 0, ts=ts or 0, nd=nd, fl=fl,
                     wn=wn, an=an, nan=nan_, t=info[o][0], era=era_of(info[o][0]), scan=scan_of[o]))
out['db_rows'] = len(rows)

res = {}
for era in ('all', 'pre', 'post'):
    for b in BANDS:
        R = [r for r in rows if r['b'] == b and (era == 'all' or r['era'] == era)]
        A = [r for r in R if r['ok']]
        N = NDES[b]
        d = dict(expected=expected[(era, b)], reached=len(A))
        # tube-obs with no surviving group in this band
        tob = collections.defaultdict(bool)
        for r in R: tob[r['o']] |= r['ok']
        d['tube_obs'] = len(tob); d['tube_obs_none'] = sum(not v for v in tob.values())
        # per-scan sums
        S = collections.defaultdict(lambda: dict(start=0., fin=0., fin10=0., steps=np.zeros(len(detcols) - 1)))
        for r in A:
            s = S[r['scan']]
            s['start'] += r['nd'][0]; s['fin'] += r['nd'][-1]
            if r['nd'][-1] > 10: s['fin10'] += r['nd'][-1]
            s['steps'] += np.nan_to_num(-np.diff(r['nd']))
        sc = [s for s in S.values() if s['fin10'] > 0]
        d['n_scans'] = len(sc)
        d['starting'] = 100 * np.mean([s['start'] for s in sc]) / N
        d['final'] = 100 * np.mean([s['fin'] for s in sc]) / N
        d['yield'] = 100 * np.mean([s['fin10'] for s in sc]) / N
        d['total_cut'] = d['starting'] - d['final']
        st = np.mean([s['steps'] for s in sc], axis=0) / N * 100
        lab = [names[c] for _, c in detcols[1:]]
        d['steps'] = sorted(((lab[i], float(st[i])) for i in range(len(lab)) if st[i] > 0), key=lambda x: -x[1])
        # sample flags
        poss = sum(r['ts'] + r['fl'].sum() for r in A)
        d['flagged'] = 100 * sum(r['fl'].sum() for r in A) / poss
        d['flag_by'] = {f: 100 * sum(r['fl'][i] for r in A) / poss for i, f in enumerate(FLAGS)}
        # mapping efficiency: weekly det-seconds into map / (N * week), mean over weeks with data
        wk = collections.defaultdict(float)
        for r in A:
            if r['nd'][-1] > 10:
                k = dt.datetime.fromtimestamp(r['t'], dt.timezone.utc).strftime('%G-W%V')
                wk[k] += r['ts'] / FS
        d['weeks_with_data'] = len(wk)
        d['map_eff'] = 100 * np.mean([v / (N * WEEK) for v in wk.values()])
        a, bnd = ERAS[era]
        d['map_eff_period'] = 100 * sum(wk.values()) / (N * (bnd - a))
        # preprocessing efficiency, archived groups only: det-s into map / (starting dets x duration)
        den = sum(r['nd'][0] * (info[r['o']][1] - info[r['o']][0]) for r in A)
        d['preproc_eff_arch'] = 100 * sum(r['ts'] / FS for r in A) / den
        # noise: per-det NET from group medians; array NET per scan
        g = [r for r in A if r['wn'] and r['wn'] > 0 and r['nd'][-1] > 10]
        d['net'] = float(np.mean([r['wn'] / np.sqrt(2) * 1e6 for r in g]))
        d['net_median_groups'] = float(np.median([r['wn'] / np.sqrt(2) * 1e6 for r in g]))
        AS = collections.defaultdict(float)
        for r in g:
            if r['an'] and r['an'] > 0:
                AS[r['scan']] += 1 / (r['an'] / np.sqrt(2) * 1e6) ** 2
        d['array_net'] = float(np.median([1 / np.sqrt(v) for v in AS.values()]))
        nb = NET_BENCH[b]
        d['net_x'] = d['net'] / nb['base']; d['anet_x'] = d['array_net'] / nb['abase']
        d['depth'] = float(depth(d['net'], d['yield'] / 100, N))
        d['depth_base'] = float(depth(nb['base'], 0.7, N)); d['depth_goal'] = float(depth(nb['goal'], 0.8, N))
        d['depth_x'] = d['depth'] / d['depth_base']
        res[f'{era}-{b}'] = d
out['bands'] = res

# ---------------- errlog: why groups never reached the archive ----------------
txt = open(ERRLOG).read()
blocks = re.split(r'(?m)^(?=\d+\.\d+, obs_)', txt)[1:]
reason = collections.Counter()
seen = set()
for blk in blocks:
    h, rest = blk.split('\n', 1)
    p = h.split(', '); o = p[1]; ws = re.findall(r"'(ws\d|f\d+)'", h); kind = p[-1]
    if len(ws) < 2 or o not in info: continue
    key = (o, ws[0], ws[1])
    if key in seen: continue
    seen.add(key)
    if kind == 'pipeline_step_error':
        stp = rest.strip().split()[0]
        why = 'all dets cut: relcal missing_factor (calibrate)' if stp == 'calibrate' else f'all dets cut: {stp}'
    elif 'LoaderError' in rest:
        why = 'LoaderError: no abscal/relcal record'
    else:
        if 'flag_turnarounds' in rest or 'scanspeed' in rest or 'get_turnaround' in rest:
            why = 'crash: flag_turnarounds'
        elif 'corotator' in rest:
            why = 'crash: pointing_model (no corotator_enc)'
        else:
            why = 'crash: other'
    e = era_of(info[o][0])
    for era in ('all', e):
        reason[(era, ws[1], why)] += 1
out['reasons'] = {f'{k[0]}|{k[1]}|{k[2]}': v for k, v in reason.items()}
json.dump(out, open('lat_summary.json', 'w'), indent=1, default=float)

# ---------------- print ----------------
print('scans', out['n_scans'], 'db rows', out['db_rows'])
for e, c in cov.items(): print(e, {k: round(v, 2) for k, v in c.items()})
hdr = 'era-band   exp    reach  reach%  tobs_none  scans start  cut  yield  final  mapeff(wk) mapeff(per) ppeff flag  NET  xB  aNET xB depth base goal xB'
print(hdr)
for k, d in res.items():
    print(f"{k:10} {d['expected']:6} {d['reached']:6} {100*d['reached']/d['expected']:5.1f} "
          f"{d['tube_obs_none']:5}/{d['tube_obs']:5} {d['n_scans']:5} {d['starting']:5.1f} {d['total_cut']:5.1f} "
          f"{d['yield']:5.1f} {d['final']:5.1f} {d['map_eff']:6.2f} ({d['weeks_with_data']}wk) {d['map_eff_period']:6.2f} "
          f"{d['preproc_eff_arch']:5.1f} {d['flagged']:5.2f} {d['net']:6.1f} {d['net_x']:.2f} "
          f"{d['array_net']:6.2f} {d['anet_x']:.2f} {d['depth']:6.1f} {d['depth_base']:6.1f} {d['depth_goal']:6.1f} {d['depth_x']:.2f}")
print('\nflags by type')
for k, d in res.items():
    print(k, {f: round(v, 2) for f, v in d['flag_by'].items()})
print('\ntop steps')
for k, d in res.items():
    print(k, [(s, round(v, 2)) for s, v in d['steps'][:6]])
print('\nreasons')
for k in sorted(reason): print(k, reason[k])
