#!/usr/bin/env python3
"""Weekly update of the ISO-SAT v4 260702 archives, stats DBs and the recent-vs-history report.

  submit  (run by scrontab every Sunday, or by hand; --dry-run writes everything but submits nothing)
      For each SAT:
        * obs list = CMB obs in the site obsdb newer than the last weekly cutoff (initially
          the newest obs in the init archive), at least LAG_HOURS old, shorter than 80 min
          (longer ones overflow so3g's 2^31-sample limit), and not already in the init
          archive; plus obs from the last RETRY_DAYS that lost groups only to missing
          metadata (the calibration products lag the data by days to weeks) or to a transient
          file-open error.
        * preprocessing job: the platform's run_script_20260702_update.slurm with only the
          job name, size, log name and obs list changed;
        * cuts/stats job (afterok): run_iso_v4_satp1_statsupdate.slurm adapted per platform,
          with aggregation always redirected to this week's scratch dir (never production);
          the stats DB is backed up first.
      Then one report job (afterany on all stats jobs) runs `report`.
  report
      Refreshes preprocessing_attrition_<p>_260702.csv (all logs, including the weekly
      ones), rebuilds the long-term archive and renders the weekly / monthly HTML reports
      (sat_quality_reports.py). Review and publishing are separate: publish_reports_site.sh.

Weekly files: /scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly/<YYYYMMDD>/ ; state per platform in
/scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly/state_<p>.json.
"""

import argparse
import datetime as dt
import glob
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)                                   # tiger/202601_v4
ISO = os.path.expanduser('~/repos/iso-sat/v4')          # shared checkout: jobs run here (tracked configs use relative contexts)
LOCAL = os.path.expanduser('~/iso-sat-local/v4')       # personal update configs, contexts, lists, run-script templates (untracked)
PRE = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/preprocessing'
CUTS = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/cuts_stats'
META = '/scratch/gpfs/SIMONSOBS/so/tracked/metadata'
WEEKLY = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly'
S_ROOT = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/cuts_stats/quality_reports'
LAG_HOURS = 6
MAX_DURATION = 80 * 60
RETRY_DAYS = 35
DROPPED_WHOLE = ('(not attempted in the logged run)', '(no log coverage for this epoch)')
GROUPS_PER_NODE = 600          # ~1.5 h per node at 56 tasks x ~440 s per group (2026-11 update runs)
MAX_NODES = 8
BACKUPS_KEPT = 4
UTC = dt.timezone.utc

SATS = {
    'satp1': dict(init=f'{PRE}/satp1_20260702_init/process_archive.sqlite'),
    'satp2': dict(init=f'{PRE}/satp2_20260702_init/process_archive.sqlite'),
    'satp3': dict(init=f'{PRE}/satp3_20260702_init_temp/process_archive.sqlite'),
}


def ro(p):
    return sqlite3.connect(f'file:{p}?mode=ro', uri=True)


def now_ts():
    return dt.datetime.now(UTC).timestamp()


def iso(t):
    return dt.datetime.fromtimestamp(t, UTC).strftime('%Y-%m-%d %H:%M')


def load_state(p):
    f = f'{WEEKLY}/state_{p}.json'
    return json.load(open(f)) if os.path.exists(f) else {}


def save_state(p, s):
    json.dump(s, open(f'{WEEKLY}/state_{p}.json', 'w'), indent=1)


# ------------------------------------------------------------------ obs lists

def archive_obs(p):
    con = ro(SATS[p]['init'])
    return {r[0] for r in con.execute('select distinct "obs:obs_id" from map')}


def build_list(p, now):
    arch = archive_obs(p)
    st = load_state(p)
    cutoff = st.get('cutoff') or max(int(o.split('_')[1]) for o in arch)
    od = ro(f'{META}/{p}/{p}_obsdb_240911m_local.sqlite')
    rows = od.execute("select obs_id, duration, wafer_slots_list from obs where type='obs' and subtype='cmb'").fetchall()
    tmax = now - LAG_HOURS * 3600
    new, too_long, slots = [], [], {}
    for o, dur, ws in rows:
        t = int(o.split('_')[1])
        slots[o] = ws or ''
        if t <= cutoff or t > tmax or o in arch:
            continue
        if dur is not None and dur >= MAX_DURATION:
            too_long.append(o)
            continue
        new.append(o)
    retry = []
    # obs a weekly run submitted that came back with nothing archived and no step error logged: the whole
    # obs was dropped before the run list, e.g. 2026-11-15 satp2, 149 obs whose uv56 tune had an index row
    # in satp2_det_match_260416m but no dataset in assignment.h5 (get_meta KeyError for the whole obs)
    submitted = set()
    for f in glob.glob(f'{WEEKLY}/*/list_{p}_*.txt'):
        submitted.update(l.strip() for l in open(f) if l.strip())
    dur_of = {o: d for o, d, _ in rows}
    att = f'{CUTS}/{p}_260702/analysis/preprocessing_attrition_{p}_260702.csv'
    if os.path.exists(att):
        import csv
        by_obs = {}
        for r in csv.DictReader(open(att)):
            t = int(r['obs_id'].split('_')[1])
            if t < now - RETRY_DAYS * 86400 or r['obs_id'] in arch:
                continue
            # retryable: metadata not there yet, or a transient read failure of a metadata/data file
            # (h5py "Unable to synchronously open file", seen 2026-11-15 for 6 satp1 + 1 satp3 obs in a 10 s window)
            retryable = ('LoaderError' in r['reason'] or 'no metadata' in r['reason'].lower()
                         or 'Unable to synchronously open file' in r['reason'] or 'Unable to open file' in r['reason']
                         or 'Could not find file' in r['reason']   # raw .g3 not yet transferred to tiger
                         or (r['obs_id'] in submitted and r['reason'] in DROPPED_WHOLE))
            by_obs.setdefault(r['obs_id'], []).append(retryable)
        retry = sorted(o for o, v in by_obs.items() if all(v) and o not in new
                       and (dur_of.get(o) is None or dur_of[o] < MAX_DURATION))
    lst = sorted(set(new) | set(retry), key=lambda o: int(o.split('_')[1]))
    n_groups = 2 * sum(len([w for w in slots.get(o, '').split(',') if w]) for o in lst)
    new_cutoff = max([int(o.split('_')[1]) for o in new] + [cutoff])
    return dict(obs=lst, new=len(new), retry=len(retry), too_long=too_long, n_groups=n_groups,
                cutoff_before=cutoff, cutoff_after=new_cutoff)


# ------------------------------------------------------------------ job scripts

def sub(text, old, new, count=1):
    assert text.count(old) == count, f'template changed? {old!r} found {text.count(old)}x'
    return text.replace(old, new)


def preproc_script(p, list_path, nodes, date):
    t = open(f'{LOCAL}/preprocessing/{p}/run_script_20260702_update.slurm').read()
    ntask = 56 * nodes
    t = sub(t, '#SBATCH --nodes=14', f'#SBATCH --nodes={nodes}')
    t = sub(t, '#SBATCH --ntasks=784', f'#SBATCH --ntasks={ntask}')
    t = sub(t, '--nproc 784', f'--nproc {ntask}')
    t = sub(t, '#SBATCH --time=12:00:00', '#SBATCH --time=04:00:00')
    t = re.sub(r'#SBATCH --job-name=SATp(\d)-preprocessing', rf'#SBATCH --job-name=SATp\1-weekly-preproc', t)
    t = re.sub(r'\(as of 2026-11-02\)', f'(weekly, {date})', t)
    t = re.sub(r'--query \$\{LOCAL_DIR\}/preprocessing/satp\d/listv4_update_20261102\.txt', f'--query {list_path}', t)
    assert list_path in t
    return t


def stats_script(p, list_path, agg_dir, date):
    t = open(f'{TOP}/run_iso_v4_satp1_statsupdate.slurm').read()
    t = sub(t, '#SBATCH --job-name=iso_v4_satp1_statsupdate', f'#SBATCH --job-name=iso_v4_{p}_weekly_stats')
    t = sub(t, '#SBATCH --nodes=16', '#SBATCH --nodes=2')
    t = sub(t, '#SBATCH --time=06:00:00', '#SBATCH --time=02:00:00')
    t = sub(t, 'SAT_TAG="satp1"', f'SAT_TAG="{p}"')
    if p == 'satp2':   # satp2 runs the plain 260702 configs (one context covers it)
        t = sub(t, '${LOCAL_DIR}/preprocessing/satp1/preprocessing_config_260702_init_update.yaml', '${BASE_DIR}/preprocessing/satp2/preprocessing_config_260702_init.yaml')
        t = sub(t, '${LOCAL_DIR}/preprocessing/satp1/preprocessing_config_260702_proc_update.yaml', '${BASE_DIR}/preprocessing/satp2/preprocessing_config_260702_proc.yaml')
    else:
        t = t.replace('preprocessing/satp1/preprocessing_config_260702_', f'preprocessing/{p}/preprocessing_config_260702_')
    t = re.sub(r'# The 23 observations recovered.*?\n(?=OBS_LIST=)', '# This week\'s obs list (new obs + metadata retries). Retries already have rows, hence --overwrite.\n', t, flags=re.S)
    t = sub(t, 'OBS_LIST="/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/merge/list_statsupdate_satp1.txt"', f'OBS_LIST="{list_path}"')
    t = sub(t, 'AGG_DIR="/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/merge/satp1_recovery_agg"', f'AGG_DIR="{agg_dir}"')
    t = t.replace('--output=%x_%j.log', f'--output={os.path.dirname(list_path)}/%x_%j.log')
    t = t.replace('--error=%x_%j.err', f'--error={os.path.dirname(list_path)}/%x_%j.err')
    assert '/cuts_stats/' not in agg_dir and 'aggregation' not in agg_dir.split('/')[-1]
    return t


def init_context(p):
    """context_file of the init config the weekly preproc template runs (satp1/satp3: *_init_update.yaml ->
    use_this_local_261102.yaml; the older 260115/260520 contexts have an obsdb that stops before 2026-11)."""
    t = open(f'{LOCAL}/preprocessing/{p}/run_script_20260702_update.slurm').read()
    m = re.search(r'\$\{(PWG_SCRIPTS_PATH|LOCAL_DIR)\}/(preprocessing/%s/preprocessing_config_\S*init\S*\.yaml)' % p, t)
    import yaml
    root = LOCAL if m.group(1) == 'LOCAL_DIR' else ISO
    return yaml.safe_load(open(f'{root}/{m.group(2)}'))['context_file']

LOADED_DETS = f'{TOP}/lat_stats/loaded_dets_lat.py'      # generic over context; same `loaded` table as the SAT DBs


def report_script(wdir, date, platforms):
    """Loaded-detector counts for the week's obs (denominator of "Loading x observing" and preprocessing
    retention), then the long-term archive (heavy, MPI imports -> srun with PMIx), then the report step."""
    loaded = '\n'.join(
        f'srun --mpi=pmix_v3 --ntasks=28 --cpus-per-task=4 --exact python3 {LOADED_DETS} --context {init_context(p)} '
        f'--obs-list {wdir}/list_{p}_{date}.txt --db-path {CUTS}/{p}_260702/databases/loaded_dets_{p}.sqlite '
        f'--nprocs 28 > {wdir}/loaded_dets_{p}.log 2>&1' for p in platforms)
    build = '\n'.join(
        f'srun --mpi=pmix_v3 --ntasks=1 --cpus-per-task=4 --mem=75G --exact python3 {TOP}/sat_quality_reports.py build '
        f'--platforms {p} > {wdir}/qr_build_{p}.log 2>&1 &' for p in platforms)
    return f"""#!/bin/bash
#SBATCH --job-name=sat-weekly-report
#SBATCH --account=simonsobs
#SBATCH --nodes=1
#SBATCH --ntasks=28
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --output={wdir}/%x_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu

cd {ISO}
{loaded}
cd {TOP}
# K_CMB copies of this week's noise aggregation, which the build merges with production
srun --mpi=pmix_v3 --ntasks=1 --cpus-per-task=4 --exact python3 {HERE}/weekly_cmb.py --date {date} --platforms {' '.join(platforms)} > {wdir}/weekly_cmb.log 2>&1
{build}
wait
# which detectors were loaded each day (init-archive dets axes): splits never-kept detectors in the focal-plane maps
srun --mpi=pmix_v3 --ntasks=1 --cpus-per-task=32 --exact python3 {TOP}/fp_loaded_build.py --platforms {' '.join(platforms)} --nproc 32 > {wdir}/fp_loaded.log 2>&1
srun --mpi=pmix_v3 --ntasks=1 --cpus-per-task=4 --exact python3 {os.path.abspath(__file__)} report --date {date} --platforms {' '.join(platforms)}
"""


def sbatch(path, dep=None, chdir=None, dry=False):
    cmd = ['sbatch', '--parsable', '--export=ALL']
    if dep:
        cmd.append(f'--dependency={dep}')
    if chdir:
        cmd.append(f'--chdir={chdir}')
    cmd.append(path)
    if dry:
        print('  [dry-run]', ' '.join(cmd))
        return 'DRY'
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    return out.split(';')[0]


def backup(path, date):
    if not os.path.exists(path):
        return
    bdir = os.path.join(os.path.dirname(path), 'weekly_backups')
    os.makedirs(bdir, exist_ok=True)
    shutil.copy2(path, f'{bdir}/{os.path.basename(path)}.{date}')
    old = sorted(glob.glob(f'{bdir}/{os.path.basename(path)}.*'))[:-BACKUPS_KEPT]
    for f in old:
        os.remove(f)


# ------------------------------------------------------------------ submit

def cmd_submit(args):
    now = now_ts()
    date = dt.datetime.fromtimestamp(now, UTC).strftime('%Y%m%d')
    wdir = f'{WEEKLY}/{date}'
    os.makedirs(wdir, exist_ok=True)
    if not args.dry_run:
        q = subprocess.run(['squeue', '--me', '-h', '-o', '%j'], capture_output=True, text=True).stdout.split()
        busy = [j for j in q if 'weekly' in j and j != 'sat-weekly-driver']
        if busy:
            print(f'previous weekly jobs still queued or running ({", ".join(sorted(set(busy)))}); skipping this week')
            return 1
    if os.environ.get('SLURM_MPI_TYPE') != 'pmix_v3':
        print('[WARN] SLURM_MPI_TYPE is not pmix_v3; the srun steps will fail at MPI_Init. Load the soconda module first.')
    summary = dict(date=date, generated=iso(now), platforms={})
    stats_jobs = []
    for p in args.platforms:
        L = build_list(p, now)
        info = {k: v for k, v in L.items() if k != 'obs'}
        info['n_obs'] = len(L['obs'])
        info['too_long'] = len(L['too_long'])
        summary['platforms'][p] = info
        print(f"{p}: {len(L['obs'])} obs ({L['new']} new since {iso(L['cutoff_before'])}, {L['retry']} metadata retries), "
              f"~{L['n_groups']} groups; {len(L['too_long'])} obs >= 80 min skipped")
        if not L['obs']:
            continue
        lp = f'{wdir}/list_{p}_{date}.txt'
        open(lp, 'w').write('\n'.join(L['obs']) + '\n')
        nodes = max(1, min(MAX_NODES, math.ceil(L['n_groups'] / GROUPS_PER_NODE)))
        pp = f'{wdir}/run_preproc_{p}_{date}.slurm'
        open(pp, 'w').write(preproc_script(p, lp, nodes, date))
        agg = f'/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/weekly_agg/{p}_{date}'
        sp = f'{wdir}/run_stats_{p}_{date}.slurm'
        open(sp, 'w').write(stats_script(p, lp, agg, date))
        if not args.dry_run:
            backup(f'{CUTS}/{p}_260702/databases/iso_v4_{p}_260702.sqlite', date)
            backup(f'{CUTS}/{p}_260702/databases/loaded_dets_{p}.sqlite', date)
        j1 = sbatch(pp, chdir=ISO, dry=args.dry_run)
        j2 = sbatch(sp, dep=f'afterok:{j1}', dry=args.dry_run)
        info.update(nodes=nodes, preproc_job=j1, stats_job=j2, list=lp)
        stats_jobs.append(j2)
        if not args.dry_run:
            st = load_state(p)
            st['cutoff'] = L['cutoff_after']
            st.setdefault('runs', []).append(dict(date=date, n_obs=len(L['obs']), preproc=j1, stats=j2))
            save_state(p, st)
            cum = f'{WEEKLY}/obslist_{p}_cumulative.txt'
            base = f'{CUTS}/{p}_260702/{p}_260702_obslist_20261103.txt'
            have = set(open(cum).read().split()) if os.path.exists(cum) else set(open(base).read().split())
            open(cum, 'w').write('\n'.join(sorted(have | set(L['obs']))) + '\n')
    rp = f'{wdir}/run_report_{date}.slurm'
    open(rp, 'w').write(report_script(wdir, date, args.platforms))
    dep = ('afterany:' + ':'.join(stats_jobs)) if stats_jobs else None
    summary['report_job'] = sbatch(rp, dep=dep, dry=args.dry_run)
    json.dump(summary, open(f'{wdir}/submit_summary.json', 'w'), indent=1)
    print(f'-> {wdir}')
    return 0


# ------------------------------------------------------------------ report

def cmd_report(args):
    sys.path.insert(0, TOP)
    import track_preprocessing_attrition as T
    wdir = f'{WEEKLY}/{args.date}'
    summ = json.load(open(f'{wdir}/submit_summary.json')) if os.path.exists(f'{wdir}/submit_summary.json') else {}
    for p in args.platforms:
        label = f'{p}_260702'
        cfg = dict(T.VERSIONS[label])
        cum = f'{WEEKLY}/obslist_{p}_cumulative.txt'
        if os.path.exists(cum):
            cfg['obs_list'] = cum
        stem = 'log_preproc_satp3_20260702_temp_update_' if p == 'satp3' else f'log_preproc_{p}_20260702_update_'
        cfg['logs'] = list(cfg['logs']) + sorted(glob.glob(f'{PRE}/{stem}*'))
        out = T.default_output_dir(label)
        csvp = f'{out}/preprocessing_attrition_{label}.csv'
        if os.path.exists(csvp):
            backup(csvp, args.date)
        T.analyze(label, cfg, out)
    # Reports: the week that ended on this Sunday (00:00 UTC) and the three before it (re-rendered so
    # metadata retries that landed since show up), and the last two complete months.
    sun = dt.datetime.strptime(args.date, '%Y%m%d')
    sun = sun - dt.timedelta(days=(sun.weekday() + 1) % 7)            # this or the previous Sunday
    m0 = (sun.replace(day=1) - dt.timedelta(days=1)).replace(day=1)
    m0 = (m0 - dt.timedelta(days=1)).replace(day=1)
    subprocess.run([sys.executable, f'{TOP}/sat_quality_reports.py', 'render', '--platforms', *args.platforms,
                    '--weekly-start', (sun - dt.timedelta(days=28)).strftime('%Y-%m-%d'),
                    '--monthly-start', m0.strftime('%Y-%m-%d'), '--stop', sun.strftime('%Y-%m-%d')], check=True)
    # run status of this week's jobs, for the record and for the review agent
    status = {}
    for p, i in summ.get('platforms', {}).items():
        st = {}
        for k in ('preproc_job', 'stats_job'):
            j = i.get(k)
            if j and j != 'DRY':
                r = subprocess.run(['sacct', '-X', '-n', '-P', '-j', j, '-o', 'State,Elapsed'], capture_output=True, text=True).stdout.strip()
                st[k] = r.split('\n')[0] if r else '?'
        # obs dropped whole before the run list (metadata loader errors are logged without the exception)
        meta_fail = []
        j = i.get('preproc_job')
        stem = 'log_preproc_satp3_20260702_temp_update_' if p == 'satp3' else f'log_preproc_{p}_20260702_update_'
        if j and j != 'DRY' and os.path.exists(f'{PRE}/{stem}{j}'):
            meta_fail = sorted(set(re.findall(r"An error occurred while processing a meta entry:\s*\n\s*spec:\s*(\{.*?\})\s*\n\s*request: \{'obs:obs_id': '([^']+)'",
                                              open(f'{PRE}/{stem}{j}', errors='replace').read())), key=lambda x: x[1])
        status[p] = dict(i, job_states=st, metadata_dropped=len({o for _, o in meta_fail}),
                         metadata_dropped_specs=sorted({sp for sp, _ in meta_fail}),
                         metadata_dropped_obs=[o for _, o in meta_fail])
        if meta_fail:
            print(f'WARNING {p}: {len({o for _, o in meta_fail})} obs dropped whole by metadata loader errors; '
                  f'specs: {sorted({sp for sp, _ in meta_fail})}')
    json.dump(dict(week_end=sun.strftime('%Y-%m-%d'), platforms=status), open(f'{wdir}/run_status.json', 'w'), indent=1)
    print(f'reports -> {S_ROOT}/index.html; run status -> {wdir}/run_status.json')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    a = sp.add_parser('submit')
    a.add_argument('--platforms', nargs='+', default=list(SATS))
    a.add_argument('--dry-run', action='store_true')
    b = sp.add_parser('report')
    b.add_argument('--date', required=True)
    b.add_argument('--platforms', nargs='+', default=list(SATS))
    args = ap.parse_args()
    return cmd_submit(args) if args.cmd == 'submit' else cmd_report(args)


if __name__ == '__main__':
    sys.exit(main())
