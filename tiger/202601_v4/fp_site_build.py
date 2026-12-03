#!/usr/bin/env python3
"""Build a static page of the SAT focal-plane detector maps, to host on the site public_html.

For the platform chosen in a drop-down: the weekly kept-only and never-kept-only videos (from fp_dethours_gif.py,
re-encoded to VP9 WebM because browsers do not play the MPEG-4 part 2 MP4s), then the never-loaded and
always-cut maps since the ISO-v4 paper period start (from fp_never_in_maps_plots.py) with per-band totals.

    fp_site_build.py [--out DIR]
    rsync -av --chmod=Du=rwx,Dg=rx,Do=rx,Fu=rw,Fg=r,Fo=r DIR/ site_login:/so/home/msilvafe/public_html/sat_focal_plane_maps/
"""

import argparse
import datetime as dt
import html
import json
import os
import shutil
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GIFS = f'{HERE}/fp_dethours_gifs'
NEVER = f'{HERE}/never_in_maps'
PLATFORMS = ['satp1', 'satp2', 'satp3']
PERIOD = {'satp1': ('2025-03-13', 'ISO-v4 paper period start'), 'satp3': ('2024-08-01', 'ISO-v4 paper period start'),
          'satp2': ('2026-04-01', 'all satp2 data; no paper period')}


def webm(src, dst):
    if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
        return
    env = dict(os.environ, LD_LIBRARY_PATH=f'{sys.prefix}/lib:' + os.environ.get('LD_LIBRARY_PATH', ''))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', src, '-c:v', 'libvpx-vp9', '-b:v', '0', '-crf', '32',
                    '-row-mt', '1', '-deadline', 'good', '-cpu-used', '4', '-pix_fmt', 'yuv420p', '-an', dst],
                   check=True, env=env)


def frames(src):
    env = dict(os.environ, LD_LIBRARY_PATH=f'{sys.prefix}/lib:' + os.environ.get('LD_LIBRARY_PATH', ''))
    r = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', src],
                       capture_output=True, text=True, env=env)
    return int(r.stdout.strip() or 0)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --bg:#f7f7f5; --card:#ffffff; --ink:#1d1d1f; --muted:#5f6368; --line:#e2e2de; --accent:#2166ac; --accent-ink:#ffffff;
        --chip:#eef3f9; --shadow:0 1px 2px rgba(0,0,0,.05), 0 2px 8px rgba(0,0,0,.04); }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#141517; --card:#1d1f22; --ink:#e8e8ea; --muted:#a0a4aa;
        --line:#2e3135; --accent:#6aa7e0; --accent-ink:#0d1117; --chip:#22303e; --shadow:none; } }
:root[data-theme="dark"] { --bg:#141517; --card:#1d1f22; --ink:#e8e8ea; --muted:#a0a4aa; --line:#2e3135; --accent:#6aa7e0;
        --accent-ink:#0d1117; --chip:#22303e; --shadow:none; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line); }
.bar { max-width:1400px; margin:0 auto; padding:12px 16px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
h1 { font-size:20px; margin:0; font-weight:650; letter-spacing:-.01em; }
.sub { color:var(--muted); font-size:13px; }
.spacer { flex:1; }
select, button { font:inherit; color:var(--ink); background:var(--card); border:1px solid var(--line); border-radius:8px; padding:6px 10px; }
select { font-weight:600; min-width:110px; }
button { cursor:pointer; }
button.primary { background:var(--accent); color:var(--accent-ink); border-color:var(--accent); font-weight:600; }
button:focus-visible, select:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
main { max-width:1400px; margin:0 auto; padding:16px; }
section { margin:8px 0 28px; }
h2 { font-size:17px; margin:0 0 4px; }
.lead { color:var(--muted); margin:0 0 12px; max-width:90ch; }
.grid { display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:16px; }
@media (max-width: 900px) { .grid { grid-template-columns:1fr; } }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px; box-shadow:var(--shadow); min-width:0; }
.card h3 { font-size:14px; margin:0 0 8px; }
video, .card img { width:100%; height:auto; display:block; border-radius:6px; background:#fff; }
.controls { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin:0 0 12px; }
.week { font-variant-numeric:tabular-nums; color:var(--muted); font-size:13px; min-width:12ch; }
.dl { font-size:12px; color:var(--muted); margin-top:6px; }
.dl a, footer a { color:var(--accent); }
table { border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; margin-top:8px; }
th, td { padding:4px 10px; border-bottom:1px solid var(--line); text-align:right; }
th:first-child, td:first-child { text-align:left; }
th { color:var(--muted); font-weight:600; }
.legend { display:flex; gap:18px; flex-wrap:wrap; font-size:13px; color:var(--muted); margin:-4px 0 12px; }
.legend b { color:var(--ink); }
footer { max-width:1400px; margin:0 auto; padding:16px; color:var(--muted); font-size:12px; border-top:1px solid var(--line); }
</style></head>
<body>
<header><div class="bar">
  <div><h1>__H1__</h1><div class="sub">__SUB__ · generated __GENERATED__</div></div>
  <div class="spacer"></div>
  <label for="plat" class="sub">__SELLABEL__</label>
  <select id="plat" aria-label="__SELLABEL__">__OPTIONS__</select>
</div></header>
<main>
<section>
  <h2>Weekly maps</h2>
  <p class="lead">One frame per Sunday-to-Sunday (UTC) week. Each frame header gives the week and the APEX PWV mean ± std
  over the whole week. Weeks with fewer than 10 h of CMB observations show "no map". The step buttons move both videos together.</p>
  <div class="legend"><span><b>Kept:</b> colour = detector-hours in the week / the band's median (red: kept much less than usual)</span>
  <span><b>Never kept:</b> black × loaded but cut every time; purple + never loaded (not tuned/biased, or no det_match/det_cal)</span></div>
  <div class="controls">
    <button id="prev" aria-label="Previous week">◀ week</button>
    <button id="play" class="primary">Play both</button>
    <button id="next" aria-label="Next week">week ▶</button>
    <label class="sub" for="speed">Speed</label>
    <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1× (5 weeks/s)</option><option value="2">2×</option></select>
    <span class="week" id="week"></span>
  </div>
  <div class="grid">
    <div class="card"><h3>Kept detectors</h3><video id="v_kept" controls muted loop playsinline preload="auto"></video>
      <div class="dl" id="dl_kept"></div></div>
    <div class="card"><h3>Never-kept detectors</h3><video id="v_never" controls muted loop playsinline preload="auto"></video>
      <div class="dl" id="dl_never"></div></div>
  </div>
</section>
<section>
  <h2 id="since">Never in the maps over the whole period</h2>
  <p class="lead" id="since_lead"></p>
  <div class="grid">
    <div class="card"><h3>Never loaded in any observation</h3><a id="a_nl" target="_blank" rel="noopener"><img id="i_nl" alt="Never-loaded detectors"></a></div>
    <div class="card"><h3>Loaded but always cut</h3><a id="a_ac" target="_blank" rel="noopener"><img id="i_ac" alt="Always-cut detectors"></a></div>
  </div>
  <div class="grid" style="margin-top:16px">
    <div class="card"><h3>Always cut, by the step that cuts them</h3><a id="a_acr" target="_blank" rel="noopener"><img id="i_acr" alt="Always-cut detectors by cut step"></a></div>
    <div class="card"><h3>How the cut step is found</h3><p class="lead" style="margin:0">__METHOD__</p></div>
  </div>
  <div class="card" style="margin-top:16px"><h3>Totals per band</h3><div id="totals"></div>
    <div class="dl">Template: every optical detector of the band in the focal plane of the UFMs that produced data in the period.
    Per-UFM counts: <a id="csv">CSV</a>.</div></div>
</section>
</main>
<footer>__FOOTER__</footer>
<script>
const DATA = __DATA__;
const FPS = 5;
const vk = document.getElementById('v_kept'), vn = document.getElementById('v_never'), vids = [vk, vn];
const sel = document.getElementById('plat'), weekEl = document.getElementById('week'), playBtn = document.getElementById('play');
function fmt(n) { return n.toLocaleString('en-US'); }
function load(p) {
  const d = DATA[p];
  vk.src = d.kept_webm; vn.src = d.never_webm;
  document.getElementById('dl_kept').innerHTML = `Download: <a href="${d.kept_mp4}">MP4</a> · <a href="${d.kept_webm}">WebM</a>`;
  document.getElementById('dl_never').innerHTML = `Download: <a href="${d.never_mp4}">MP4</a> · <a href="${d.never_webm}">WebM</a>`;
  for (const [id, img] of [['nl', d.never_loaded_png], ['ac', d.always_cut_png], ['acr', d.always_cut_reason_png]]) {
    document.getElementById('i_' + id).src = img; document.getElementById('a_' + id).href = img;
  }
  document.getElementById('since_lead').textContent =
    `${d.label}: ${d.start} → ${d.stop} (${d.period_note}). A detector counts as never loaded if it is in no preprocessing group on any day `
    + `of the period, and as always cut if it was loaded at least once but never had detector-hours in the maps.`;
  document.getElementById('csv').href = d.csv;
  let h = '<table><thead><tr><th>Band</th><th>Template</th><th>Never loaded</th><th>Always cut</th><th>Kept at least once</th></tr></thead><tbody>';
  for (const r of d.totals) h += `<tr><td>${r.band}</td><td>${fmt(r.template)}</td><td>${fmt(r.never_loaded)} (${(100*r.never_loaded/r.template).toFixed(1)}%)</td>`
    + `<td>${fmt(r.always_cut)} (${(100*r.always_cut/r.template).toFixed(1)}%)</td><td>${fmt(r.kept_at_least_once)}</td></tr>`;
  document.getElementById('totals').innerHTML = h + '</tbody></table>';
  setSpeed(); setPlaying(false); showWeek();
  try { history.replaceState(null, '', '#' + p); } catch (e) {}
}
function frameOf(v) { return Math.min(Math.floor(v.currentTime * FPS + 1e-3), DATA[sel.value].frames - 1); }
function showWeek() { const n = DATA[sel.value].frames; weekEl.textContent = `week ${frameOf(vk) + 1} of ${n}`; }
function step(k) {
  setPlaying(false);
  const n = DATA[sel.value].frames, f = ((frameOf(vk) + k) % n + n) % n;
  for (const v of vids) v.currentTime = (f + 0.5) / FPS;
}
function setPlaying(on) {
  for (const v of vids) { if (on) { v.currentTime = vk.currentTime; v.play().catch(() => {}); } else v.pause(); }
  playBtn.textContent = on ? 'Pause both' : 'Play both';
}
function setSpeed() { const s = parseFloat(document.getElementById('speed').value); for (const v of vids) v.playbackRate = s; }
playBtn.onclick = () => setPlaying(vk.paused);
document.getElementById('prev').onclick = () => step(-1);
document.getElementById('next').onclick = () => step(1);
document.getElementById('speed').onchange = setSpeed;
vk.addEventListener('timeupdate', showWeek); vk.addEventListener('seeked', showWeek);
sel.onchange = () => load(sel.value);
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT') return;
  if (e.key === 'ArrowLeft') { step(-1); e.preventDefault(); }
  if (e.key === 'ArrowRight') { step(1); e.preventDefault(); }
  if (e.key === ' ') { setPlaying(vk.paused); e.preventDefault(); }
});
const h = location.hash.slice(1);
sel.value = DATA[h] ? h : sel.options[0].value;
load(sel.value);
</script>
</body></html>
"""


SAT = dict(platforms=PLATFORMS, labels={p: p for p in PLATFORMS}, period=PERIOD, gifs=GIFS, never=NEVER,
           title='SAT Focal-Plane Maps', h1='SAT focal-plane detector maps', sub='ISO-SAT v4 (260702)', sel_label='Platform',
           method='Every saved step of the init-layer preprocessing archive keeps a per-detector <code>valid</code> flag: the detectors still alive when the step ran. A detector is cut by the select between the last saved step where it is alive and the next one (this reproduces the stats-database cut cascade exactly). Detectors that survive the init layer but are not in the noise aggregation were cut in the proc layer. Each always-cut detector is coloured by the step that removed it in most of its observations. In a 60-observation sample per platform, the fp_flags / detcal_nan_cuts group is mostly fp_flags (no focal-plane pointing) on satp1 and satp3 and all detcal_nan_cuts on satp2; the noise group is mostly white noise above the maximum, then f<sub>knee</sub> &gt; 7 Hz (satp3: mostly cut_bad_dist or missing relcal).',
           footer='Detector-hours: K_CMB noise aggregation (production + weekly supplements). Loaded: the dets axis of the init-layer\npreprocessing archive groups. Made with fp_dethours_gif.py, fp_never_in_maps_plots.py and fp_site_build.py\n(so_data_exploration/tiger/202601_v4).')


def build(out, stop, cfg):
    """Write <out>/index.html and <out>/media/ for the platforms (or tubes) in cfg."""
    media = f'{out}/media'
    os.makedirs(media, exist_ok=True)
    data = {}
    for p in cfg['platforms']:
        d = {'label': cfg['labels'][p]}
        for L in ('kept', 'never'):
            src = f"{cfg['gifs']}/fp_dethours_{p}_weekly_{L}.mp4"
            shutil.copy2(src, f'{media}/{p}_{L}.mp4')
            webm(src, f'{media}/{p}_{L}.webm')
            d[f'{L}_mp4'], d[f'{L}_webm'] = f'media/{p}_{L}.mp4', f'media/{p}_{L}.webm'
        d['frames'] = frames(f'{media}/{p}_kept.webm')
        for k in ('never_loaded', 'always_cut', 'always_cut_reason'):
            shutil.copy2(f"{cfg['never']}/{p}_{k}.png", f'{media}/{p}_{k}.png')
            d[f'{k}_png'] = f'media/{p}_{k}.png'
        shutil.copy2(f"{cfg['never']}/{p}_never_in_maps_per_ufm.csv", f'{media}/{p}_never_in_maps_per_ufm.csv')
        d['csv'] = f'media/{p}_never_in_maps_per_ufm.csv'
        df = pd.read_csv(f'{media}/{p}_never_in_maps_per_ufm.csv')
        d['totals'] = (df.groupby('band')[['template', 'never_loaded', 'always_cut', 'kept_at_least_once']].sum()
                       .reset_index().to_dict('records'))
        d['start'], d['period_note'], d['stop'] = cfg['period'][p][0], cfg['period'][p][1], stop
        data[p] = d
    page = PAGE
    for k, v in (('__DATA__', json.dumps(data, default=int)), ('__TITLE__', cfg['title']), ('__H1__', cfg['h1']),
                 ('__SUB__', cfg['sub']), ('__SELLABEL__', cfg['sel_label']), ('__METHOD__', cfg['method']),
                 ('__FOOTER__', cfg['footer']),
                 ('__OPTIONS__', ''.join(f'<option value="{p}">{html.escape(cfg["labels"][p])}</option>' for p in cfg['platforms'])),
                 ('__GENERATED__', html.escape(dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')))):
        page = page.replace(k, v)
    open(f'{out}/index.html', 'w').write(page)
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs)
    print(f'{out}/index.html ({size / 1e6:.0f} MB with media); frames: ' + ', '.join(f'{p} {data[p]["frames"]}' for p in cfg['platforms']))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=f'{HERE}/fp_detector_maps_site')
    ap.add_argument('--stop', default='2026-11-30')
    a = ap.parse_args()
    build(a.out, a.stop, SAT)


if __name__ == '__main__':
    main()
