#!/usr/bin/env python3
"""LAT focal-plane detector-map page (one drop-down entry per optics tube), from lat_fp_build.py outputs.

Loads <tube>_fp.npz into the SAT renderers' caches (sat_quality_reports._FP / _FPL / BANDS) under the key lat_<tube>,
then runs, unchanged:
  fp_dethours_gif.py        weekly kept-only and never-kept-only GIF + MP4 per tube (needs ffmpeg)
  fp_never_in_maps_plots.py never-loaded / always-cut / always-cut-by-step maps over the period
  fp_site_build.build       the static page (VP9 WebM videos, plots, per-band totals; needs ffmpeg with libvpx-vp9)
Paths, period and page text come from the same YAML config as lat_fp_build.py (its `site:` block).

    lat_fp_site.py --config CFG [--fp-dir DIR] [--skip-videos]
    rsync -av --chmod=Du=rwx,Dg=rx,Do=rx,Fu=rw,Fg=r,Fo=r <site.out>/ site_login:/so/home/msilvafe/public_html/lat_focal_plane_maps/
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
sys.path.insert(0, TOP)
sys.path.insert(0, HERE)
import sat_quality_reports as Q  # noqa: E402
import fp_dethours_gif as G  # noqa: E402
import fp_never_in_maps_plots as P  # noqa: E402
import fp_site_build as W  # noqa: E402
import lat_fp_build as L  # noqa: E402

import apex_pwv_archive as A  # noqa: E402

# colour per cut label; labels not listed here get the remaining colours, then grey
COLOURS = {'fp_flags': '#a6761d', 'detcal_nan_cuts': '#d95f02', 'det_bias_flags': '#66a61e',
           'glitches / relcal missing': '#e6ab02', 'noise': '#7570b3', 'jumps (2pi)': '#1b9e77'}
SPARE = ['#e7298a', '#1f78b4', '#b15928', '#6a3d9a']
NICE = {'fp_flags': 'fp_flags (no focal-plane pointing)', 'detcal_nan_cuts': 'detcal_nan_cuts (NaN det_cal)',
        'noise': 'noise (white-noise bounds)'}


def reason_style(reasons, counts_total):
    """REASON_STYLE for fp_never_in_maps_plots: the six largest cut labels by colour, the rest as 'other'."""
    cut = [(r, c) for r, c in zip(reasons, counts_total) if r not in ('kept',) and c > 0]
    top = [r for r, _ in sorted(cut, key=lambda x: -x[1]) if r not in ('other', 'group lost after preprocessing')][:6]
    spare = iter(SPARE)
    style = [(r, NICE.get(r, r), COLOURS.get(r) or next(spare, '#999999')) for r in top]
    rest = [r for r, _ in cut if r not in top]
    return style + [('other', 'other (' + ', '.join(rest) + ')' if rest else 'other', '#7f7f7f')]


METHOD = ('Every saved step of the single-layer preprocessing archive keeps a per-detector <code>valid</code> flag: the '
          'detectors still alive when the step ran. A detector is cut by the select between the last saved step where it is '
          'alive and the next one; the survivors are exactly the detectors in the noise aggregation. Each always-cut detector '
          'is coloured by the step that removed it in most of its observations. On the LAT fp_flags and detcal_nan_cuts are '
          'separate steps (detectors fp_flags cuts have no focal-plane position, so they are not on these maps); '
          '"glitches / relcal missing" combines the glitch select with the relcal missing-factor cut that follows it.')
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--fp-dir', default=None, help='where the <tube>_fp.npz are (default: the config out)')
    ap.add_argument('--skip-videos', action='store_true')
    a = ap.parse_args()
    L.CFG.update(L.load_config(a.config))
    site = L.CFG['site']
    start, week_stop, stop, note = site['start'], site['week_stop'], site['stop'], site['period_note']
    fp_dir = a.fp_dir or L.CFG['out']
    gifs, never = f"{site['work']}/videos", f"{site['work']}/never_in_maps"
    os.makedirs(never, exist_ok=True)
    pw = site.get('pwv_dirs') or []
    if pw:                                     # APEX PWV for the frame headers (read-only; never fetched)
        A.TRACKED = pw[0]
        A.LOCAL = pw[1] if len(pw) > 1 else pw[0]
    matched = set(L.readout_to_det().values())
    keys, totals = [], {}
    for f in sorted(os.listdir(fp_dir)):
        if not f.endswith('_fp.npz'):
            continue
        tube = f[:-len('_fp.npz')]
        z = dict(np.load(f'{fp_dir}/{f}', allow_pickle=True))
        key = f'lat_{tube}'
        bands = [b for b in L.CFG['bands'] if f'{b}_det_id' in z]
        Q._FP[key], Q._FPL[key], Q.BANDS[key] = z, z, bands
        G.LABEL[key] = P.LABEL[key] = f'LAT {tube}'
        G.START[key] = start                 # videos cover the page period, like the maps
        P.START[key], P.PERIOD_NOTE[key] = start, note
        keys.append(key)
        R = list(z['reasons'])
        d0, d1 = P.day(start), P.day(stop)
        for b in bands:                      # inputs of the always-cut-by-step and det_match-split maps
            c = z[f'{b}_counts']
            for r, x in zip(R, c.sum(0)):
                totals[r] = totals.get(r, 0) + int(x)
            d = P.per_band(key, b, d0, d1)
            cut = c[:, 1:]
            dom = np.array(R[1:])[np.argmax(cut, 1)]
            np.savez_compressed(f'{never}/{key}_{b}_never_in_maps_reasons.npz', det_id=z[f'{b}_det_id'], always_cut=d['always_cut'],
                                never_loaded=d['never_loaded'], no_det_match=~np.isin(z[f'{b}_det_id'], list(matched)),
                                dominant=dom, dominant_frac=cut.max(1) / np.maximum(cut.sum(1), 1),
                                n_loaded_groups=c.sum(1), n_kept_groups=c[:, 0])
    P.REASONS_DIR, P.ATTR_SCRIPT = never, 'lat_fp_build.py'
    P.REASON_STYLE = reason_style(list(totals), list(totals.values()))
    if not a.skip_videos:
        for layer in ('kept', 'never'):
            sys.argv = ['fp_dethours_gif.py', '--platforms', *keys, '--stop', week_stop, '--layers', layer,
                        '--duration', '200', '--out-dir', gifs]
            G.main()
    sys.argv = ['fp_never_in_maps_plots.py', '--platforms', *keys, '--stop', stop, '--out-dir', never]
    P.main()
    rows = []
    for key in keys:
        df = pd.read_csv(f'{never}/{key}_never_in_maps_per_ufm.csv')
        rows.append(df.groupby('band')[['template', 'never_loaded', 'always_cut', 'kept_at_least_once']].sum().assign(tube=key))
    print(pd.concat(rows).to_string())
    footer = (f"{site['source']}. Detector-hours: noise aggregation survivors. Loaded: the dets axis of each preprocessing "
              'group. Detectors with no focal-plane position (the ones fp_flags cuts) cannot be drawn and are not counted. '
              'Made with lat_fp_build.py, lat_fp_site.py, fp_dethours_gif.py, fp_never_in_maps_plots.py and fp_site_build.py '
              '(so_data_exploration/tiger/202601_v4).')
    cfg = dict(platforms=keys, labels={k: f'LAT {k[4:]}' for k in keys}, period={k: (start, note) for k in keys},
               gifs=gifs, never=never, title='LAT Focal-Plane Maps', h1='LAT focal-plane detector maps',
               sub=site['sub'], sel_label='Optics tube', method=METHOD, footer=footer)
    W.build(site['out'], stop, cfg)


if __name__ == '__main__':
    main()
