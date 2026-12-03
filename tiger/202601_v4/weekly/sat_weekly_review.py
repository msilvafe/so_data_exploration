#!/usr/bin/env python3
"""Publish-time steps for the weekly SAT reports: agent review, job approval, rsync to the site public_html.

Run by hand on a tiger LOGIN node (the API and the site login host are not reachable from compute nodes):

    sat_weekly_review.py --review            review the newest week, then ask about jobs and rsync
    sat_weekly_review.py --review --dry-run  build the prompt and print the claude command only
    sat_weekly_review.py                     no review: just the job questions (if any) and rsync

The review runs Claude Code headless (`claude -p`) with read-only tools: Read, Grep, Glob and
one Bash command, qr_query.py (SELECT-only on databases opened mode=ro). It cannot write files,
fetch from the web or submit jobs. Its answer is saved to
    /scratch/gpfs/SIMONSOBS/users/ms3067/qr_agent/<week>/review.md
which is private: it is not copied to the site. Any job it proposes is saved under proposed/,
checked against the limits below, shown to you, and submitted only if you answer y.

Needs the Claude Code CLI on PATH and a credential: `claude` logged in once interactively,
CLAUDE_CODE_OAUTH_TOKEN from `claude setup-token`, or ANTHROPIC_API_KEY.
"""

import argparse
import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = '/scratch/gpfs/SIMONSOBS/env/v0.6.24/soconda_v0.6.24/bin/python3'
QQ = f'{HERE}/qr_query.py'
REPORTS = '/scratch/gpfs/SIMONSOBS/sat-iso/v4/cuts_stats/quality_reports'
AGENT = '/scratch/gpfs/SIMONSOBS/users/ms3067/qr_agent'
READ_DIRS = [REPORTS, '/scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly', '/scratch/gpfs/SIMONSOBS/sat-iso/v4/cuts_stats',
             '/scratch/gpfs/SIMONSOBS/sat-iso/v4/preprocessing', AGENT]
# `site_login` is the ssh host in ~/.ssh/config (login.simonsobs.org; password + TOTP).
SITE_DST = 'site_login:/so/home/msilvafe/public_html/sat_quality_reports/'
# The user's CLAUDE.md asks for fable on "judging whether a result or anomaly is real" and
# "designing a non-obvious analysis"; override with --model.
MODEL = 'claude-fable-5-2'
MAX_NODES, MAX_HOURS = 2, 4
FORBIDDEN_WRITE = re.compile(r'(>|>>|tee|cp|mv|rm|sqlite3)\s+[^\n]*(cuts_stats/[^/\s]+/(databases|aggregation)|preprocessing/[^/\s]+/process_archive|/so/tracked)')


def newest_week():
    ws = sorted(glob.glob(f'{REPORTS}/combined/weekly/*_*/data.json'))
    return os.path.basename(os.path.dirname(ws[-1])) if ws else None


def week_block(week):
    lines = []
    for scope in ('combined', 'satp1', 'satp2', 'satp3'):
        d = f'{REPORTS}/{scope}/weekly/{week}'
        if os.path.exists(f'{d}/data.json'):
            lines.append(f'- {scope}: `{d}/data.json` (page: `{d}/report.html`)')
    a, b = week.split('_')
    month_end = dt.datetime.strptime(b, '%Y%m%d')
    if month_end.day <= 7:   # a month ended during this week: include its report
        m0 = (month_end.replace(day=1) - dt.timedelta(days=1)).replace(day=1)
        lab = f'{m0:%Y%m%d}_{month_end.replace(day=1):%Y%m%d}'
        for scope in ('combined', 'satp1', 'satp2', 'satp3'):
            d = f'{REPORTS}/{scope}/monthly/{lab}'
            if os.path.exists(f'{d}/data.json'):
                lines.append(f'- monthly {scope}: `{d}/data.json`')
    return f'Week {a} to {b} (Sunday to Sunday, UTC).\n' + '\n'.join(lines)


def build_prompt(week):
    prev = sorted(glob.glob(f'{AGENT}/*_*/review.md'), reverse=True)
    prev = [p for p in prev if f'/{week}/' not in p][:4]
    t = open(f'{HERE}/review_prompt.md').read()
    return (t.replace('{WEEK_BLOCK}', week_block(week))
             .replace('{PREVIOUS_REVIEWS}', ', '.join(f'`{p}`' for p in prev) or 'none yet')
             .replace('{KNOWN_ISSUES}', f'`{AGENT}/known_issues.md`')
             .replace('{QUERY_CMD}', f'{PY} {QQ}'))


def claude_cmd(model):
    cmd = ['claude', '-p', '--model', model, '--output-format', 'text', '--max-turns', '80',
           '--allowedTools', 'Read', 'Grep', 'Glob', f'Bash({PY} {QQ}:*)',
           '--disallowedTools', 'Write', 'Edit', 'NotebookEdit', 'WebFetch', 'WebSearch']
    for d in READ_DIRS:
        cmd += ['--add-dir', d]
    return cmd


def extract_jobs(review, outdir):
    jobs = re.findall(r'```slurm\s+name=([\w.\-]+)\s*\n(.*?)```', review, flags=re.S)
    os.makedirs(outdir, exist_ok=True)
    out = []
    for name, body in jobs:
        name = name if name.endswith('.slurm') else name + '.slurm'
        path = f'{outdir}/{name}'
        open(path, 'w').write(body)
        out.append((path, check_job(body)))
    return out


def check_job(body):
    problems = []
    if not re.search(r'#SBATCH\s+--account=simonsobs', body):
        problems.append('no --account=simonsobs')
    m = re.search(r'#SBATCH\s+(?:--nodes=|-N\s*)(\d+)', body)
    if m and int(m.group(1)) > MAX_NODES:
        problems.append(f'{m.group(1)} nodes > {MAX_NODES}')
    m = re.search(r'#SBATCH\s+(?:--time=|-t\s*)(\d+(?:-\d+)?):?(\d+)?', body)
    if m:
        h = int(m.group(1).split('-')[-1]) + 24 * (int(m.group(1).split('-')[0]) if '-' in m.group(1) else 0)
        if h > MAX_HOURS or (h == MAX_HOURS and m.group(2) and int(m.group(2)) > 0):
            problems.append(f'time limit above {MAX_HOURS} h')
    else:
        problems.append('no --time')
    if FORBIDDEN_WRITE.search(body):
        problems.append('appears to write to an archive, stats DB, aggregation or tracked metadata')
    return problems


def ask(q):
    try:
        return input(q + ' [y/N] ').strip().lower() == 'y'
    except EOFError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--week', help='YYYYMMDD_YYYYMMDD; default: newest weekly report')
    ap.add_argument('--review', action='store_true', help='run the agent review first')
    ap.add_argument('--redo', action='store_true', help='review again even if review.md exists')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--dry-run', action='store_true', help='print the prompt and command; run nothing')
    ap.add_argument('--no-publish', action='store_true')
    a = ap.parse_args()
    week = a.week or newest_week()
    if not week:
        sys.exit('no weekly report found under ' + REPORTS)
    wdir = f'{AGENT}/{week}'
    os.makedirs(wdir, exist_ok=True)
    print(f'week {week}')

    if a.review:
        out = f'{wdir}/review.md'
        prompt = build_prompt(week)
        open(f'{wdir}/prompt.md', 'w').write(prompt)
        cmd = claude_cmd(a.model)
        if a.dry_run:
            print('prompt ->', f'{wdir}/prompt.md')
            print('command:', ' '.join(f"'{c}'" if (' ' in c or '(' in c) else c for c in cmd), '<', f'{wdir}/prompt.md')
            return 0
        if os.path.exists(out) and not a.redo:
            print(f'review exists: {out} (use --redo to run it again)')
        elif not shutil.which('claude'):
            print('Claude Code CLI not found on PATH; skipping the review. Install it once with\n'
                  '  curl -fsSL https://claude.ai/install.sh | bash\n'
                  'then run `claude` once to log in (or set CLAUDE_CODE_OAUTH_TOKEN / ANTHROPIC_API_KEY).')
        else:
            print(f'running the review with {a.model} (read-only tools; this takes a few minutes) ...')
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=wdir)
            open(f'{wdir}/claude_stderr.log', 'w').write(r.stderr)
            if r.returncode != 0 or not r.stdout.strip():
                print(f'review failed (exit {r.returncode}); see {wdir}/claude_stderr.log')
            else:
                open(out, 'w').write(f'<!-- {a.model}, {dt.datetime.now():%Y-%m-%d %H:%M} -->\n' + r.stdout)
                print(f'review -> {out}')
        if os.path.exists(out):
            txt = open(out).read()
            m = re.search(r'### Verdict\s*\n(.*?)(\n###|\Z)', txt, flags=re.S)
            if m:
                print('\nVerdict:', m.group(1).strip(), '\n')
            jobs = extract_jobs(txt, f'{wdir}/proposed')
            submitted = json.load(open(f'{wdir}/submitted.json')) if os.path.exists(f'{wdir}/submitted.json') else {}
            for path, problems in jobs:
                if path in submitted:
                    print(f'{os.path.basename(path)}: already submitted as {submitted[path]}')
                    continue
                print('=' * 78 + f'\nproposed job {path}\n' + '-' * 78)
                print(open(path).read())
                if problems:
                    print('NOT SUBMITTABLE as written: ' + '; '.join(problems) + ' (edit the file and rerun to submit)')
                    continue
                if ask(f'Submit {os.path.basename(path)}?'):
                    os.makedirs(f'{AGENT}/jobs', exist_ok=True)
                    env = dict(os.environ, SLURM_MPI_TYPE='pmix_v3')
                    r = subprocess.run(['sbatch', '--parsable', '--export=ALL', path], capture_output=True, text=True, env=env)
                    jid = r.stdout.strip() or r.stderr.strip()
                    print('->', jid)
                    submitted[path] = jid
                    json.dump(submitted, open(f'{wdir}/submitted.json', 'w'), indent=1)

    if not a.no_publish:
        print('\nThe site public_html is served on the web. The agent review stays private and is not copied.')
        if ask(f'rsync {REPORTS}/ to {SITE_DST}?'):
            subprocess.run(['rsync', '-av', '--chmod=Du=rwx,Dg=rx,Do=rx,Fu=rw,Fg=r,Fo=r', '--exclude=longterm/',
                            f'{REPORTS}/', SITE_DST], check=False)
            print('->', SITE_DST)
    return 0


if __name__ == '__main__':
    sys.exit(main())
