"""Shared inputs and definitions for the lat_20261130 (LAT full/v1) data-summary numbers and figures.

Adapted from tiger/202601_v4/lat_stats/lat_summary.py and make_lat_20261114_figures.py for the NERSC
full/v1 archive (13 tubes), post-alignment data only: 2025-09-01 .. 2026-11-20 (START below). Everything the summary and figure scripts compute starts
from load() here, so the page numbers and the figures use the same rows and definitions.

Definitions (see the brief, nersc/LAT_FULL_V1_SESSION_PROMPT.md):
  * scan       tube-obs whose start times fall within 5 min of the first start of the cluster
  * designed   860 x UFMs of the band's flavour that appear in obsdb stream_ids_list in that calendar month
               (MF/UHF only). The LF tube (o6, one MFM, f030/f040) has no designed count in the brief; its
               yields are not computed (counts only).
  * noise      relcal-pW: this config calibrates to pW and applies relcal; there is no abscal in the
               context, so there is no K_CMB NET, map depth or v3r7 comparison. NET-equivalent =
               noise_T_white_noise_q50 / sqrt(2), reported in aW rt(s) (1 aW = 1e-6 pW).
  * flags      the stats DB counts flagged samples per flag excluding earlier flags, so the columns are
               disjoint and their sum is the union; flagged fraction = sum(flags) / total_samples
               (total_samples = final dets x n_samples, flagged included).
  * map eff    sum over groups with > 10 final dets of (total_samples - flagged) / f_samp, divided by
               designed x calendar seconds.
"""
import collections
import datetime as dt
import glob
import os
import re
import sqlite3

import numpy as np

VERSION = 'lat_20261130'
QUACK = f'/global/cfs/cdirs/sobs/users/msilvafe/shared_files/quack_data/{VERSION}'
CS = f'{QUACK}/cuts_and_stats'
DB = f'{CS}/databases/cuts_stats_{VERSION}.sqlite'
LOADED = f'{CS}/databases/loaded_dets_{VERSION}.sqlite'
AGG = f'{CS}/aggregation'
OBSLIST = f'{QUACK}/obslist_{VERSION}.txt'
ANALYSIS = f'{QUACK}/analysis'
ARCH = '/global/cfs/cdirs/sobs/lat-iso/full/v1/preprocessing/archives'
ERRLOG = f'{ARCH}/errlog.txt'
CONFIG = '/global/cfs/cdirs/sobs/lat-iso/full/v1/preprocessing/configs/lat_cfg_261119.yaml'
CONTEXT = '/global/cfs/cdirs/sobs/lat-iso/full/v1/contexts/use_this_261119.yaml'
ODB = '/global/cfs/cdirs/sobs/metadata/lat/lat_obsdb_240911m_local.sqlite'
EODB = '/global/cfs/cdirs/sobs/users/mhasse/work/250514/enhanced_obsdbs/lat_obsdb_251114m.sqlite'   # not used since APEX
# APEX PWV, the archive sotodlib.io.ancil fills (one h5 per 2e6 s block); the SAT reports read the same archive at
# Princeton (tiger/202601_v4/apex_pwv_archive.py). Per tube-obs median = the obsdb's apex_pwv_mean (probe_apex.out).
APEX = '/global/cfs/cdirs/sobs/metadata/ancil/pwv-apex'
RELCAL = '/global/cfs/cdirs/sobs/metadata/lat/manifests/relcal/lat_relcal_261118r1/db_local.sqlite'

FS = 200.0                      # n_samples / duration = 200.00 for every obs in the list (probe_phase3.out)
WEEK = 7 * 86400.0
NPER_UFM = 860
BANDS = ['f090', 'f150', 'f220', 'f280', 'f030', 'f040']
MFUHF = ['f090', 'f150', 'f220', 'f280']
FLAV = {'mf': ['f090', 'f150'], 'uhf': ['f220', 'f280'], 'lf': ['f030', 'f040']}
FLAV_OF = {b: f for f, bs in FLAV.items() for b in bs}
FLAGS = ['smurfgaps', 'acu_drops', 'turnaround_flags', 'source_flags', 'jumps_2pi', 'jumps_slow', 'glitches']
TO_AW = 1e6                     # relcal-pW -> aW
STEP_NAMES = []
LOWMED_FRAC = 0.3               # see load(): near-zero-noise groups left out of the array NET-equivalent


def utc(*a):
    return dt.datetime(*a, tzinfo=dt.timezone.utc)


def ts(*a):
    return utc(*a).timestamp()


def ts2dt(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc)


def month_key(t):
    return ts2dt(t).strftime('%Y-%m')


def month_start(t):
    d = ts2dt(t)
    return utc(d.year, d.month, 1)


def week_start(t):
    """Sunday 00:00 UTC on or before t (the brief's Sunday-to-Sunday weeks)."""
    d = ts2dt(t)
    d = d - dt.timedelta(days=(d.weekday() + 1) % 7)
    return utc(d.year, d.month, d.day)


# Eras (brief: provenance M. McCrackan, 2026-11-14). 2026-01-01 .. ASO start has no era in the brief; it is
# reported on its own ("pre-ASO 2026") rather than folded into ISO or ASO.
ASO_START = ts(2026, 4, 26, 14, 30)
# The page covers post-alignment data only (user's request, 2026-12-01; same start as lat_20261114): the
# commissioning (to 2025-05-31) and ISO pre-alignment (06-01 - 08-31) eras are left out of every number and
# figure. load() reports how much was left out so the coverage section can say so.
START = ts(2025, 9, 1)
ERAS = collections.OrderedDict([
    ('iso_post', (ts(2025, 9, 1), ts(2026, 1, 1))),
    ('pre_aso_2026', (ts(2026, 1, 1), ASO_START)),
    ('aso', (ASO_START, ts(2026, 11, 20, 19, 30))),
])
ERA_LABEL = {'iso_post': 'ISO post-alignment (2025-09-01 – 12-31)',
             'pre_aso_2026': 'Pre-ASO 2026 (01-01 – 04-26 14:30)', 'aso': 'ASO (2026-04-26 14:30 – 11-20)'}
# ISO phases (brief): deep56 07-24 to 10-10; type1/type2/phase1 scan tests 10-10 to 10-29; type3 to 12-12
ISO_PHASES = [('ISO deep56 / Type 1 (2025-09-01 – 10-10)', ts(2025, 9, 1), ts(2025, 10, 10)),
              ('ISO scan-type tests (10-10 – 10-29)', ts(2025, 10, 10), ts(2025, 10, 29)),
              ('ISO Type 3 (10-29 – 12-12)', ts(2025, 10, 29), ts(2025, 12, 13))]


def era_of(t):
    for e, (a, b) in ERAS.items():
        if a <= t < b:
            return e
    return None


def week_ndes_seconds(ndes, wk, band):
    """Designed detectors x seconds for the week starting wk, clipped to the data window (the first week
    starts on Sunday 2025-08-31, before START); the month is taken at the clipped start."""
    lo = max(wk.timestamp(), START)
    hi = min(wk.timestamp() + WEEK, ERAS['aso'][1])
    return ndes.get((month_key(lo), band), 0) * max(0.0, hi - lo)


# PWV as in the SAT reports (tiger/202601_v4/sat_recent_vs_history.py): zenith APEX PWV, the median of the APEX
# samples during the tube-obs; the 2 mm cut (wiki section 2.1b, observing-efficiency curves 2-3, dry-only metrics)
# and the expectation bins. Line of sight (APEX / sin(el_center)) only for the page's s55/s56 figures.
DRY_PWV = 2.0
PWV_BINS = [0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 99]
PWV_LOS_BINS = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 20]


def load_apex(t0, t1):
    """Raw APEX PWV [mm] in [t0 - 1 h, t1 + 1 h): sorted, finite, 0 < pwv < 99 (apex_pwv_archive.load)."""
    import h5py
    B = 2_000_000
    T, P = [], []
    for b in range(int(t0 // B) * B, int(t1) + 1, B):
        f = f'{APEX}/apex_pwv_{b}.h5'
        if os.path.exists(f):
            with h5py.File(f, 'r') as h:
                x = h['apex_pwv'][:]
            T.append(np.asarray(x['timestamp'], float))
            P.append(np.asarray(x['pwv'], float))
    if not T:
        return np.zeros(0), np.zeros(0)
    t, p = np.concatenate(T), np.concatenate(P)
    t, i = np.unique(t, return_index=True)
    p = p[i]
    ok = np.isfinite(p) & (p > 0) & (p < 99) & (t >= t0 - 3600) & (t < t1 + 3600)
    return t[ok], p[ok]


def obs_pwv(starts, stops, t, p):
    """Median APEX PWV during each [start, stop); the next sample if it is < 30 min after the start and none
    fall inside (sat_recent_vs_history.obs_pwv)."""
    i0, i1 = np.searchsorted(t, starts), np.searchsorted(t, stops)
    out = np.full(len(starts), np.nan)
    for k, (a, b) in enumerate(zip(i0, i1)):
        if b > a:
            out[k] = np.median(p[a:b])
        elif 0 < a < len(t) and t[a] - starts[k] < 1800:
            out[k] = p[a]
    return out


def scan_units(R, D):
    """Per scan (tube-obs starting within 300 s) of DB rows R (one band): start, duration (union of its tube-obs
    with this band), final detectors of archived groups, unflagged share of their samples, scan PWV (median of
    its tube-obs; None if unknown). For the SAT wiki's observing-efficiency curves (section 2.4):
      curve 1: scans with final detectors > 0; curve 2: + PWV < 2 mm (unknown counts as dry, as the SAT wiki)
      and final detectors > 10; curve 3: curve 2 x the unflagged share."""
    U = {}
    for r in R:
        u = U.setdefault(r['scan'], dict(t=D['scan_start'][r['scan']], iv=set(), nf=0., ts=0., fl=0.,
                                         pwv=D['scan_pwv'].get(r['scan'])))
        u['iv'].add((r['t'], r['t'] + r['dur']))
        if r['ok']:
            u['nf'] += r['nf']
            u['ts'] += r['ts']
            u['fl'] += r['fl'].sum()
    for u in U.values():
        u['dur'] = union_seconds(list(u.pop('iv')))
        u['unflag'] = 1 - u['fl'] / u['ts'] if u['ts'] else 0.0
        u['c1'] = u['nf'] > 0
        u['c2'] = (u['pwv'] is None or u['pwv'] < DRY_PWV) and u['nf'] > 10
    return U


def pwv_bin_stats(R, bins=PWV_BINS, key='pwv'):
    """Per PWV bin (zenith APEX by default; key='pwv_los' for line of sight), over DB rows R (one band): groups,
    archive share, detectors kept, the main cut steps (% of starting detectors of archived groups), flagged samples
    and the NET-equivalent median."""
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        S = [r for r in R if r[key] is not None and lo <= r[key] < hi]
        A = [r for r in S if r['ok']]
        d = dict(lo=lo, hi=hi, groups=len(S))
        if S:
            d['reached'] = 100 * len(A) / len(S)
        if A:
            n0 = sum(r['n0'] for r in A)
            d['kept'] = 100 * sum(r['nf'] for r in A) / n0 if n0 else None
            st = sum(np.nan_to_num(-np.diff(r['nd'])) for r in A)
            d['cut'] = {k: 100 * float(v) / n0 for k, v in zip(STEP_NAMES[1:], st) if v > 0} if n0 else {}
            tsm = sum(r['ts'] for r in A)
            d['flagged'] = 100 * sum(r['fl'].sum() for r in A) / tsm if tsm else None
            g = [r['wn'] / np.sqrt(2) * TO_AW for r in A if r['nf'] > 10 and r['wn'] and r['wn'] > 0]
            d['net_med'] = float(np.median(g)) if g else None
            d['n_noise'] = len(g)
        out.append(d)
    return out


def relcal_segments():
    con = sqlite3.connect(f'file:{RELCAL}?mode=ro', uri=True)
    return [(f, lo, hi) for f, lo, hi in con.execute(
        'select f.name, m.`obs:timestamp__lo`, m.`obs:timestamp__hi` from map m join files f on f.id=m.file_id '
        'order by m.`obs:timestamp__lo`')]


def union_seconds(iv):
    tot, cs, ce = 0.0, None, None
    for s, e in sorted(iv):
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + (ce - cs if cs is not None else 0.0)


def errlog_cause(kind, body):
    """One label per lost group, from its last errlog entry."""
    if kind == 'pipeline_step_error':
        step = body.strip().split()[0] if body.strip() else '?'
        return f'all dets cut: {step}'
    m = re.search(r"<class '([^']+)'>: (.*)", body)
    cls = m.group(1).split('.')[-1] if m else '?'
    msg = m.group(2) if m else ''
    if cls == 'LoaderError':
        return 'LoaderError: no metadata record'
    if 'turnaround' in body or 'scanspeed' in body:
        return 'crash: flag_turnarounds'
    if 'corotator' in body:
        return 'crash: pointing_model (no corotator_enc)'
    return f'crash: {cls}'


def read_errlog(keys=None):
    """Last errlog entry per (obs, wafer, band) -> (kind, cause, first body line)."""
    txt = open(ERRLOG).read()
    out = {}
    for blk in re.split(r'(?m)^(?=\d+\.\d+, obs_)', txt)[1:]:
        h, _, rest = blk.partition('\n')
        m = re.match(r"^(\d+\.\d+), (obs_\S+), \[np\.str_\('(\w+|ws\.)'\), np\.str_\('(\w+)'\)\], (\S+)", h)
        if not m:
            continue
        k = (m.group(2), m.group(3), m.group(4))
        if keys is not None and k not in keys:
            continue
        out[k] = (m.group(5), errlog_cause(m.group(5), rest), rest.strip().split('\n')[0][:200])
    return out


def load(with_pwv=True):
    """Obs info, scans, designed counts and one dict per stats-DB row."""
    ids = [l.strip() for l in open(OBSLIST) if l.strip()]
    odb = sqlite3.connect(f'file:{ODB}?mode=ro', uri=True)
    info = {r[0]: r[1:] for r in odb.execute(
        'select obs_id,start_time,stop_time,tube_slot,tube_flavor,wafer_slots_list,stream_ids_list,el_center from obs')}
    ids = [o for o in ids if o in info]
    excluded = [o for o in ids if info[o][0] < START]
    ids = [o for o in ids if info[o][0] >= START]
    idset = set(ids)
    pwv, apex = {}, (np.zeros(0), np.zeros(0))
    if with_pwv:
        apex = load_apex(START - 86400, max(info[o][1] for o in ids) + 86400)
        v = obs_pwv(np.array([info[o][0] for o in ids], float), np.array([info[o][1] for o in ids], float), *apex)
        pwv = {o: float(x) for o, x in zip(ids, v) if np.isfinite(x)}

    scan_of, sc, s0 = {}, -1, -1e18
    for o in sorted(ids, key=lambda o: info[o][0]):
        if info[o][0] - s0 > 300:
            sc += 1
            s0 = info[o][0]
        scan_of[o] = sc
    scan_start = {}
    for o in ids:
        scan_start[scan_of[o]] = min(scan_start.get(scan_of[o], 1e18), info[o][0])
    # scan PWV: median of its tube-obs (they overlap in time)
    sp = collections.defaultdict(list)
    for o in ids:
        if o in pwv:
            sp[scan_of[o]].append(pwv[o])
    scan_pwv = {s: float(np.median(v)) for s, v in sp.items()}

    # designed detectors per (month, band): UFMs of the band's flavour seen in obsdb that month
    ufms = collections.defaultdict(set)
    for o in ids:
        for s in (info[o][5] or '').split(','):
            if s.strip():
                ufms[(month_key(info[o][0]), info[o][3])].add(s.strip())
    ndes = collections.defaultdict(int)
    for (mk, flav), u in ufms.items():
        if flav in ('mf', 'uhf'):
            for b in FLAV[flav]:
                ndes[(mk, b)] = NPER_UFM * len(u)
    # months with no observations keep the previous month's count (the hardware is still installed), so
    # calendar time with no data counts against the efficiencies instead of dropping out of the denominator
    m = month_start(min(info[o][0] for o in ids))
    last = month_start(max(info[o][0] for o in ids))
    prev = {b: 0 for b in MFUHF}
    while m <= last:
        mk = m.strftime('%Y-%m')
        for b in MFUHF:
            if ndes.get((mk, b), 0) == 0:
                ndes[(mk, b)] = prev[b]
            prev[b] = ndes[(mk, b)]
        m = utc(m.year + (m.month == 12), m.month % 12 + 1, 1)

    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    cols = [r[1] for r in con.execute('PRAGMA table_info(obs)')]
    detcols = sorted((int(m.group(1)), c) for c in cols for m in [re.match(r'^det_(\d+)_.+_ndets$', c)] if m)
    detcols = [c for _, c in detcols]
    q = ('select obs_id,wafer,band,success,total_samples,' + ','.join(detcols) + ',' + ','.join(FLAGS)
         + ',noise_T_white_noise_q50,noise_T_array_noise,noise_T_fknee_q50 from obs')
    rows = []
    n_ex = [0, 0]
    nd_ = len(detcols)
    for r in con.execute(q):
        o, w, b, ok, tsm = r[:5]
        if o not in idset:
            n_ex[0] += 1
            n_ex[1] += bool(ok) and (tsm or 0) > 0
            continue
        nd = np.array([x if x is not None else np.nan for x in r[5:5 + nd_]], float)
        fl = np.array([x or 0 for x in r[5 + nd_:5 + nd_ + len(FLAGS)]], float)
        wn, an, fk = r[-3:]
        st, sp = info[o][0], info[o][1]
        rows.append(dict(o=o, w=w, b=b, ok=bool(ok) and (tsm or 0) > 0, ts=float(tsm or 0), nd=nd, fl=fl,
                         n0=nd[0] if np.isfinite(nd[0]) else 0.0, nf=nd[-1] if np.isfinite(nd[-1]) else 0.0,
                         wn=wn, an=an, fk=fk, t=st, dur=sp - st, scan=scan_of[o], tube=info[o][2], era=era_of(st),
                         month=month_key(st), pwv=pwv.get(o), el=info[o][6], spwv=scan_pwv.get(scan_of[o]),
                         pwv_los=(pwv[o] / np.sin(np.radians(info[o][6]))
                                  if o in pwv and info[o][6] and info[o][6] > 0 else None)))
    # groups whose median white noise is < 0.3x the band's monthly median (over groups with > 10 final dets):
    # near-zero-noise groups, which no cut removes in this config (page section 5.4). They are left out of the
    # array NET-equivalent (an inverse-variance sum they would dominate) but kept everywhere else.
    med = collections.defaultdict(list)
    for r in rows:
        if r['ok'] and r['nf'] > 10 and r['wn'] and r['wn'] > 0:
            med[(r['month'], r['b'])].append(r['wn'])
    med = {k: float(np.median(v)) for k, v in med.items()}
    for r in rows:
        r['lowmed'] = bool(r['wn'] and r['wn'] > 0 and (r['month'], r['b']) in med
                           and r['wn'] < LOWMED_FRAC * med[(r['month'], r['b'])])
    exc = dict(tube_obs=len(excluded), groups=n_ex[0], groups_archived=n_ex[1],
               acquired_h=union_seconds([(info[o][0], info[o][1]) for o in excluded]) / 3600,
               first=ts2dt(min(info[o][0] for o in excluded)).isoformat() if excluded else None)
    global STEP_NAMES
    STEP_NAMES = step_labels(detcols)
    return dict(excluded=exc, scan_start=scan_start, ids=ids, info=info, scan_of=scan_of, ndes=ndes, ufms=ufms, detcols=detcols, rows=rows, pwv=pwv,
                scan_pwv=scan_pwv, apex=apex)


def step_labels(detcols):
    """Readable names for the det_N_<step>_ndets columns; repeated step names get their pipeline role."""
    # lat_cfg_261119.yaml: jumps #1 = twopi_jumps, #2 = slow_jumps; calibrate #1 = phase_to_pW (no select),
    # #2 = relcal.rel_factor with select cut_array relcal.missing_factor
    role = {'jumps #1': 'jumps (2pi)', 'jumps #2': 'jumps (slow)', 'calibrate #1': 'calibrate (phase to pW)',
            'calibrate #2': 'relcal missing_factor'}
    raw = [re.match(r'^det_\d+_(.+)_ndets$', c).group(1) for c in detcols]
    cnt = collections.Counter(raw)
    seen = collections.Counter()
    out = []
    for c, n in zip(detcols, raw):
        seen[n] += 1
        lab = n if cnt[n] == 1 else f'{n} #{seen[n]}'
        out.append(role.get(lab, lab))
    return out
