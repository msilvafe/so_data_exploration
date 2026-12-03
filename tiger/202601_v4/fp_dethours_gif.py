#!/usr/bin/env python3
"""Animated GIF of the weekly focal-plane detector-hours map, one frame per Sunday-to-Sunday UTC week.

Each frame is the "Where on the focal plane the detector-hours came from" map of the weekly quality
reports (sat_quality_reports.fig_fp_map, same numbers), drawn with matplotlib, with the week and the
APEX PWV mean and standard deviation over the whole week (apex_pwv_archive.load, no ESO queries) in a
large header. Weeks with fewer than FP_MIN_HOURS of CMB observations get a frame that says so,
so the animation keeps calendar time.

    fp_dethours_gif.py --platforms satp1 satp2 satp3 [--stop 2026-11-29] [--out-dir DIR] [--max-frames N] [--duration MS] [--layers all|kept|never]
    fp_dethours_gif.py --retime --duration 300      # change the speed of the existing GIFs (and rewrite their MP4s) without re-rendering

Each GIF gets an MP4 next to it with the same frames and timing (pause or step frame by frame in a video player).
"""

import argparse
import datetime as dt
import io
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

import apex_pwv_archive as apex  # noqa: E402
import sat_quality_reports as Q  # noqa: E402

UTC = dt.timezone.utc
LABEL = {}                      # platform key -> title text (default: the key itself)
START = {}                      # platform key -> 'YYYY-MM-DD': no week before this one (default: the first fp day)
LAYER_TAG = {'kept': 'kept detectors only', 'never': 'never-kept detectors only'}
NOT_LOADED = Q.FP_NOT_LOADED    # purple +: template detector not in any init-archive group that week
CMAP = LinearSegmentedColormap.from_list('fp', [(v, c) for v, c in Q.FP_SCALE])
NOTE = re.compile(r'(f\d{3}): median detector kept (\d+)% of the (\d+) h; (\d+)% of detectors below 0\.5× median, (\d+) never kept')
FEW = re.compile(r'(f\d{3}): only ([\d.]+) h of CMB observations')


def weeks(p, stop):
    """Sunday 00:00 UTC weeks from the one holding the first fp day (or START[p], if later) to the last ending on or
    before stop."""
    z = Q.fp_data(p)
    d0 = min(int(z[f'{b}_obs_day'].min()) for b in Q.BANDS[p] if f'{b}_obs_day' in z)
    if p in START:
        d0 = max(d0, int(dt.datetime.strptime(START[p], '%Y-%m-%d').replace(tzinfo=UTC).timestamp()) // Q.DAY)
    a = dt.datetime.fromtimestamp(d0 * Q.DAY, UTC)
    a = (a - dt.timedelta(days=(a.weekday() + 1) % 7)).replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    while (a + dt.timedelta(days=7)).timestamp() <= stop:
        out.append((a.timestamp(), (a + dt.timedelta(days=7)).timestamp()))
        a += dt.timedelta(days=7)
    return out


def limits(p):
    """Fixed xi/eta limits per band over the whole focal plane, so frames do not jump."""
    z = Q.fp_data(p)
    lim = {}
    for b in Q.BANDS[p]:
        if f'{b}_xi' in z:
            xi, eta = np.degrees(z[f'{b}_xi']), np.degrees(z[f'{b}_eta'])
            ok = np.isfinite(xi) & np.isfinite(eta)
            span = max(np.ptp(xi[ok]), np.ptp(eta[ok]))
            pad = 0.5 if span > 5 else 0.05 * span          # SAT: 0.5 deg; LAT tubes (~1 deg): 5%
            lim[b] = (xi[ok].min() - pad, xi[ok].max() + pad, eta[ok].min() - pad, eta[ok].max() + pad)
    return lim


def frame(p, a0, a1, lim, layers='all'):
    fig_d, note = Q.fig_fp_map(p, a0, a1)
    t, pw = apex.load(a0, a1)
    cov_h = len(np.unique(t // 600)) / 6          # hours of the week with APEX data (10-min bins)
    pwv = (f'PWV {np.mean(pw):.2f} ± {np.std(pw):.2f} mm  (APEX, mean ± std over the week'
           + (f'; APEX data for only {cov_h:.0f} of {(a1 - a0) / 3600:.0f} h)' if cov_h < 0.9 * (a1 - a0) / 3600 else ')')
           if len(pw) else 'PWV: no APEX data this week')
    bands = list(lim)
    info = {m.group(1): m for m in NOTE.finditer(note)}
    few = {m.group(1): float(m.group(2)) for m in FEW.finditer(note)}
    traces = {}
    for tr in (fig_d or {}).get('data', []):
        j = 0 if tr['xaxis'] == 'x' else int(tr['xaxis'][1:]) - 1
        traces.setdefault(j, []).append(tr)
    # fig_fp_map numbers its subplots over the bands that are in the npz, in BANDS order
    fp_bands = [b for b in Q.BANDS[p] if f'{b}_det_id' in Q.fp_data(p)]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    w0, w1 = (dt.datetime.fromtimestamp(x, UTC).strftime('%Y-%m-%d') for x in (a0, a1))
    fig.text(0.5, 0.955, f'{LABEL.get(p, p)}   {w0} → {w1}', ha='center', va='center', fontsize=28, fontweight='bold')
    if layers != 'all':
        fig.text(0.99, 0.955, LAYER_TAG[layers], ha='right', va='center', fontsize=13, color='#555')
    fig.text(0.5, 0.895, pwv, ha='center', va='center', fontsize=20 if len(pwv) < 60 else 17)
    axes = [fig.add_axes([0.06 + 0.46 * j, 0.11, 0.38, 0.70]) for j in range(len(bands))]
    sc, split = None, {}
    for j, (b, ax) in enumerate(zip(bands, axes)):
        x0, x1, y0, y1 = lim[b]
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect('equal')
        ax.set_xlabel(f'{b}: xi [deg]', fontsize=12)
        if j == 0:
            ax.set_ylabel('eta [deg]', fontsize=12)
        ax.grid(color='#eee', lw=0.8)
        ax.set_axisbelow(True)
        k = fp_bands.index(b)
        for tr in traces.get(k, []):
            x, y = np.asarray(tr['x'], float), np.asarray(tr['y'], float)
            if 'coloraxis' in tr['marker']:
                if layers == 'never':
                    continue
                sc = ax.scatter(x, y, c=np.asarray(tr['marker']['color'], float), cmap=CMAP, vmin=0, vmax=2, s=7, lw=0)
            else:
                if layers == 'kept':
                    continue
                big = layers != 'all'
                grp = tr.get('legendgroup')
                if grp == 'never':           # no fp_loaded.npz coverage for this interval: one never-kept layer
                    ax.scatter(x, y, marker='x', c='#525252' if not big else 'black', s=9 if big else 6, lw=0.8 if big else 0.6)
                    continue
                n0, n1 = split.get(b, (0, 0))
                if grp == 'cut':
                    split[b] = (len(x), n1)
                    ax.scatter(x, y, marker='x', c='black', s=10 if big else 7, lw=0.8 if big else 0.7)
                else:
                    split[b] = (n0, len(x))
                    ax.scatter(x, y, marker='+', c=NOT_LOADED, s=14 if big else 10, lw=0.9 if big else 0.8)
        if b in info:
            m = info[b]
            nk = (f'never kept: {split[b][0]} cut, {split[b][1]} not loaded' if b in split
                  else f'{m.group(5)} never kept')
            ax.set_title(f'{b}: {m.group(3)} h CMB; median det kept {m.group(2)}%; {m.group(4)}% < 0.5× median\n{nk}',
                         fontsize=11)
        else:
            h = few.get(b, 0.0)
            ax.set_title(f'{b}: {h:.1f} h CMB', fontsize=12)
            ax.text(0.5, 0.5, f'no map\n(fewer than {Q.FP_MIN_HOURS} h of CMB observations)', transform=ax.transAxes,
                    ha='center', va='center', fontsize=16, color='#777')
    if split:
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], ls='', marker='x', color='black', ms=7, mew=1.2, label='loaded, cut every time this week'),
              Line2D([], [], ls='', marker='+', color=NOT_LOADED, ms=9, mew=1.4,
                     label='never loaded this week (not tuned/biased, no det_match or det_cal)')]
        fig.legend(handles=hs, loc='lower center', ncol=2, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 0.0))
    if layers == 'never':
        if not split:
            fig.text(0.935, 0.45, 'x: detector never kept this week\n(cut every time, or never tuned)', rotation=90,
                     ha='center', va='center', fontsize=12)
    else:
        cax = fig.add_axes([0.93, 0.11, 0.012, 0.70])
        cb = fig.colorbar(sc if sc is not None else plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 2)), cax=cax)
        cb.set_label('detector-hours fraction / band median', fontsize=11)
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def mp4_writer(out, duration_ms, size):
    """ffmpeg process taking raw RGB frames on stdin; MPEG-4 part 2 (this ffmpeg has no libx264), one frame per week.

    /usr/bin/ffmpeg on tiger needs libfftw3.so.3, which the soconda env provides."""
    import subprocess
    env = dict(os.environ, LD_LIBRARY_PATH=f'{sys.prefix}/lib:' + os.environ.get('LD_LIBRARY_PATH', ''))
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{size[0]}x{size[1]}',
           '-framerate', f'{1000 / duration_ms:g}', '-i', '-', '-c:v', 'mpeg4', '-q:v', '2', '-pix_fmt', 'yuv420p', out]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, env=env)


def frame_copy(g, i):
    g.seek(i)
    return g.copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--platforms', nargs='+', default=['satp1', 'satp2', 'satp3'])
    ap.add_argument('--stop', default=None, help='last week end, YYYY-MM-DD (default: the last Sunday)')
    ap.add_argument('--out-dir', default=f'{HERE}/fp_dethours_gifs')
    ap.add_argument('--max-frames', type=int, default=None, help='only the first N weeks (testing)')
    ap.add_argument('--png', action='store_true', help='also save each frame as a PNG')
    ap.add_argument('--duration', type=int, default=200, help='ms per frame (default 200)')
    ap.add_argument('--no-mp4', action='store_true', help='skip the MP4 written next to each GIF (same frames and timing)')
    ap.add_argument('--layers', choices=['all', 'kept', 'never'], default='all',
                    help='all: dots and x; kept: only the coloured dots; never: only the never-kept x (file suffix _kept/_never)')
    ap.add_argument('--retime', action='store_true', help='only re-save the existing GIFs in --out-dir with --duration (no re-render)')
    a = ap.parse_args()
    if a.stop:
        stop = dt.datetime.strptime(a.stop, '%Y-%m-%d').replace(tzinfo=UTC).timestamp()
    else:
        today = dt.datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        stop = (today - dt.timedelta(days=(today.weekday() + 1) % 7)).timestamp()
    os.makedirs(a.out_dir, exist_ok=True)
    for p in a.platforms:
        out = f'{a.out_dir}/fp_dethours_{p}_weekly' + ('' if a.layers == 'all' else f'_{a.layers}') + '.gif'
        if a.retime:
            g = Image.open(out)
            fr = [frame_copy(g, i) for i in range(g.n_frames)]
            fr[0].save(out, save_all=True, append_images=fr[1:], duration=a.duration, loop=0)
            if not a.no_mp4:
                mp = mp4_writer(out[:-4] + '.mp4', a.duration, fr[0].size)
                for im in fr:
                    mp.stdin.write(im.convert('RGB').tobytes())
                mp.stdin.close()
                mp.wait()
            print(f'{p}: {len(fr)} frames, {a.duration} ms each -> {out}' + ('' if a.no_mp4 else ' (+ .mp4)'))
            continue
        if Q.fp_data(p) is None:
            print(f'{p}: no fp_dethours.npz, skipped')
            continue
        lim = limits(p)
        ws = weeks(p, stop)[:a.max_frames]
        frames, mp = [], None
        for i, (a0, a1) in enumerate(ws):
            im = frame(p, a0, a1, lim, a.layers)
            if not a.no_mp4:
                mp = mp or mp4_writer(out[:-4] + '.mp4', a.duration, im.size)
                mp.stdin.write(im.tobytes())
            if a.png:
                im.save(f'{a.out_dir}/{p}_{dt.datetime.fromtimestamp(a0, UTC):%Y%m%d}' + ('' if a.layers == 'all' else f'_{a.layers}') + '.png')
            frames.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
            print(f'{p}: {i + 1}/{len(ws)}', end='\r', flush=True)
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=a.duration, loop=0, optimize=True)
        if mp:
            mp.stdin.close()
            mp.wait()
        print(f'{p}: {len(frames)} weeks -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
