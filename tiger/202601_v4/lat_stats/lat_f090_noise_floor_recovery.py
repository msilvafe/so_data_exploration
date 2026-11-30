"""What lowering the f090 `noise` min_noise would recover, from the
lat_f090_noise_floor.py sample (dets.npz, groups.csv), scaled to the full
Sep-Dec numbers on the LAT data-summary page.

Light I/O only (npz + stats sqlite). Prints the table and writes
    <figures>/lat_f090_noise_floor_recovery_lat_20261114.png

Scaling to the page:
  * the sample's survivors at threshold t, per (tube, wafer), divided by its
    survivors at 250, is applied to the full Sep-Dec f090 surviving-detector
    count of that wafer (stats DB, sum of det_34_noise_ndets); summed over the
    12 f090 wafers this gives R(t) = surviving(t) / surviving(250).
  * yield(t) = 56.7% x R(t); map eff(t) = 31.2% x R(t). This assumes recovered
    detectors have the same flagged-sample fraction as the survivors, and only
    `tod_stats` (no select) follows `noise`, so no later step cuts them.
  * per-detector NET: page definition (mean over groups with > 10 survivors of
    median white noise / sqrt 2); the sample's ratio NET(t)/NET(250) scales the
    page's 245.0 uK rt s.
  * array NET: per obs, (sum over surviving f090 dets of 1/wn^2)^-1/2 / sqrt 2;
    the median over obs of the ratio to t=250 scales the page's
    0.66 x 4.62 uK rt s.

Usage:  python3 lat_f090_noise_floor_recovery.py [--out DIR]
"""
import argparse
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SAMPLE = '/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/lat_f090_noise_floor/'
DB = ('/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/'
      'lat_20261114/databases/cuts_stats_lat_20261114.sqlite')
OUT = ('/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/'
       'lat_20261114/analysis/figures')
VERSION, TEL = 'lat_20261114', 'lat'
T0 = 1756684800  # 2025-09-01

# Sep-Dec f090 numbers on the page (section 1.2 / 3.2 / 3.3)
PAGE_YIELD, PAGE_MAPEFF, PAGE_NET = 56.7, 31.2, 245.0
PAGE_ANET = 0.66 * 4.62
NET_V3R6 = (361.0, 254.2)     # bolocalc V3r6 f090 detector NET, baseline / goal
ANET_V3R6 = (4.62, 3.13)      # V3r6 f090 array NET, baseline / goal
MAX_NOISE = 9.0e-4
CURRENT, RECOMMENDED = 250, 175
THRESH = np.sort(np.append(np.arange(250, 99, -10), 175))[::-1]  # uK_CMB / rt Hz
TUBES = ['lati1', 'lati3', 'lati4', 'lati6']
TUBE_COL = {'lati1': '#1f77b4', 'lati3': '#9467bd', 'lati4': '#ff7f0e',
            'lati6': '#8c564b'}
STYLE = {'scatter': '#2ca02c', 'line': 'darkgreen'}


def load():
    d = dict(np.load(SAMPLE + 'dets.npz'))
    s = d['band'] == 'f090'
    d = {k: v[s] for k, v in d.items()}
    d['wn'] = d['wn_K'] * 1e6
    d['wn_pW'] = d['wn_K'] / (d['abscal_cmb'] * d['rel_factor']) * 1e6  # aW/rtHz
    return d


def db_survivors():
    con = sqlite3.connect(DB)
    rows = con.execute(
        "select substr(obs_id,16,5), wafer, sum(det_34_noise_ndets), "
        "sum(det_33_psd_ndets) from obs where band='f090' and timestamp>=? "
        "and det_33_psd_ndets>0 group by 1,2", (T0,)).fetchall()
    con.close()
    return {(t, w): (int(s), int(e)) for t, w, s, e in rows}


def compute(d):
    wn = d['wn']
    keep_max = wn <= MAX_NOISE * 1e6
    res = {'t': THRESH}
    res['frac_all'] = np.array([(wn < t).mean() for t in THRESH])
    for tb in TUBES:
        s = d['tube'] == tb
        res['frac_' + tb] = np.array([(wn[s] < t).mean() for t in THRESH])
    res['wafers'] = {}
    for st in np.unique(d['stream_id']):
        s = d['stream_id'] == st
        res['wafers'][st] = np.array([(wn[s] < t).mean() for t in THRESH])

    # yield / map-eff scaling, stratified by (tube, wafer)
    dbs = db_survivors()
    num = np.zeros(len(THRESH))
    den = 0.0
    for (tb, ws), (n_surv, n_ent) in dbs.items():
        s = (d['tube'] == tb) & (d['wafer'] == ws)
        if not s.any():
            raise RuntimeError(f'no sample dets for {tb} {ws}')
        surv = np.array([((wn[s] >= t) & keep_max[s]).sum() for t in THRESH])
        num += n_surv * surv / surv[0]
        den += n_surv
    res['R'] = num / den
    res['db'] = dbs

    # per-detector NET (page definition) and array NET
    gkey = np.char.add(np.char.add(d['obs_id'], '|'), d['wafer'])
    net = []
    anet_ratio = []
    for t in THRESH:
        ok = (wn >= t) & keep_max
        meds = []
        for g in np.unique(gkey):
            s = (gkey == g) & ok
            if s.sum() > 10:
                meds.append(np.median(wn[s]) / np.sqrt(2))
        net.append(np.mean(meds))
    res['net_sample'] = np.array(net)
    obs = np.unique(d['obs_id'])
    a = np.zeros((len(THRESH), len(obs)))
    for i, t in enumerate(THRESH):
        ok = (wn >= t) & keep_max
        for j, o in enumerate(obs):
            s = ok & (d['obs_id'] == o)
            a[i, j] = np.sum(1.0 / wn[s] ** 2) ** -0.5 / np.sqrt(2)
    res['anet_ratio'] = np.median(a / a[0], axis=1)
    return res


def report(d, res):
    wn = d['wn']
    print(f"sample: {len(wn)} f090 dets entering `noise`, "
          f"{len(np.unique(d['obs_id']))} obs")
    tot_s = sum(v[0] for v in res['db'].values())
    tot_e = sum(v[1] for v in res['db'].values())
    print(f"full Sep-Dec f090 (DB): {tot_e} entering `noise`, {tot_s} survive "
          f"({100*(1-tot_s/tot_e):.1f}% cut)")
    print(f"\n{'min':>4} {'cut_all%':>8} " +
          ' '.join(f'{t[3:]+"%":>6}' for t in TUBES) +
          f" {'mv34%':>6} {'mv14%':>6} {'R':>6} {'yield%':>7} {'mapeff%':>7} "
          f"{'NET':>6} {'aNET':>6} {'NET/V3r6':>8} {'aNET/V3r6':>9}")
    for i, t in enumerate(THRESH):
        R = res['R'][i]
        net = PAGE_NET * res['net_sample'][i] / res['net_sample'][0]
        anet = PAGE_ANET * res['anet_ratio'][i]
        print(f"{t:4d} {100*res['frac_all'][i]:8.1f} " +
              ' '.join(f"{100*res['frac_'+tb][i]:6.1f}" for tb in TUBES) +
              f" {100*res['wafers']['ufm_mv34'][i]:6.1f} "
              f"{100*res['wafers']['ufm_mv14'][i]:6.1f} {R:6.3f} "
              f"{PAGE_YIELD*R:7.1f} {PAGE_MAPEFF*R:7.1f} {net:6.1f} {anet:6.2f} "
              f"{net/NET_V3R6[0]:8.3f} {anet/ANET_V3R6[0]:9.3f}")
    print("\nsample per-det NET (uK rt s, page definition) at 250:",
          f"{res['net_sample'][0]:.1f}")
    # what is being recovered: detectors between 175 and 250
    s = (wn >= RECOMMENDED) & (wn < CURRENT)
    k = (wn >= CURRENT) & (wn <= MAX_NOISE * 1e6)
    print(f"\nrecovered between {RECOMMENDED} and {CURRENT}: {s.sum()} dets; "
          f"wn_pW median {np.median(d['wn_pW'][s]):.1f} "
          f"(q05-q95 {np.percentile(d['wn_pW'][s],5):.1f}-"
          f"{np.percentile(d['wn_pW'][s],95):.1f}) aW/rtHz, vs current survivors "
          f"{np.median(d['wn_pW'][k]):.1f} "
          f"({np.percentile(d['wn_pW'][k],5):.1f}-{np.percentile(d['wn_pW'][k],95):.1f})")
    dark = np.hypot(10.19, 7.72)  # V3r6 f090 bolometer + readout NEP, no photon noise
    print(f"  below the V3r6 no-photon NEP ({dark:.1f} aW/rtHz): "
          f"{100*(d['wn_pW'][s] < dark).mean():.1f}% of recovered, "
          f"{100*(d['wn_pW'][k] < dark).mean():.1f}% of current survivors")
    for lo, hi in [(100, 175), (0, 100)]:
        s = (wn >= lo) & (wn < hi)
        if s.any():
            print(f"  {lo}-{hi} uK: {s.sum()} dets, wn_pW median "
                  f"{np.median(d['wn_pW'][s]):.1f}, "
                  f"{100*(d['wn_pW'][s] < dark).mean():.0f}% below {dark:.1f}, by stream "
                  f"{dict(zip(*np.unique(d['stream_id'][s], return_counts=True)))}")
        else:
            print(f"  {lo}-{hi} uK: 0 dets")


def vlines(ax):
    ax.axvline(CURRENT, color='black', linestyle='-.', linewidth=1.5,
               label=f'Current ({CURRENT})')
    ax.axvline(RECOMMENDED, color='purple', linestyle=':', linewidth=2,
               label=f'Recommended ({RECOMMENDED})')


def finish(ax, title, ylabel, loc='best'):
    ax.set_xlabel('f090 min_noise [µK$_{CMB}$/√Hz]', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlim(THRESH[0] + 5, THRESH[-1] - 5)   # 250 on the left, lowering to the right
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.set_axisbelow(True)
    ax.legend(loc=loc, fontsize=9)


def plot(res, path):
    t = res['t']
    fig, axes = plt.subplots(2, 3, figsize=(30, 12))
    ax = axes[0, 0]
    ax.plot(t, 100 * res['frac_all'], 'o-', color=STYLE['line'], linewidth=2.5,
            markersize=6, label='All f090 (sample)')
    for tb in TUBES:
        ax.plot(t, 100 * res['frac_' + tb], 'o-', color=TUBE_COL[tb],
                linewidth=1.5, markersize=4, alpha=0.8, label=tb.replace('lat', ''))
    vlines(ax)
    finish(ax, 'f090 dets cut by min_noise, by tube', '% of f090 dets entering noise')

    ax = axes[0, 1]
    for st, f in res['wafers'].items():
        hl = {'ufm_mv34': ('red', 'mv34 (i3 ws2)'),
              'ufm_mv14': ('orange', 'mv14 (i4 ws0)')}.get(st)
        if hl:
            ax.plot(t, 100 * f, 'o-', color=hl[0], linewidth=2.5, markersize=6,
                    label=hl[1])
        else:
            ax.plot(t, 100 * f, 'o-', color='grey', linewidth=1, markersize=3,
                    alpha=0.5)
    ax.plot([], [], 'o-', color='grey', alpha=0.5, label='other 10 UFMs')
    vlines(ax)
    finish(ax, 'f090 dets cut by min_noise, by UFM', '% of f090 dets entering noise')

    ax = axes[0, 2]
    net = PAGE_NET * res['net_sample'] / res['net_sample'][0]
    ax.plot(t, net, 'o-', color=STYLE['line'], linewidth=2.5, markersize=6,
            label='Sep–Dec per-detector NET (scaled)')
    ax.axhline(NET_V3R6[0], color='orange', linestyle='--', linewidth=2,
               label=f'V3r6 baseline ({NET_V3R6[0]:.0f})')
    ax.axhline(NET_V3R6[1], color='green', linestyle='--', linewidth=2,
               label=f'V3r6 goal ({NET_V3R6[1]:.0f})')
    vlines(ax)
    finish(ax, 'f090 per-detector NET', 'NET [µK√s]')
    ax.set_ylim(200, 380)

    ax = axes[1, 0]
    ax.plot(t, PAGE_YIELD * res['R'], 'o-', color=STYLE['line'], linewidth=2.5,
            markersize=6, label='Sep–Dec f090 yield (scaled)')
    ax.axhline(70, color='red', linestyle='--', linewidth=2, label='Baseline (0.7)')
    ax.axhline(80, color='orange', linestyle='--', linewidth=2, label='Goal (0.8)')
    vlines(ax)
    finish(ax, 'f090 detector yield', 'Yield [% of designed]')
    ax.set_ylim(50, 85)

    ax = axes[1, 1]
    ax.plot(t, PAGE_MAPEFF * res['R'], 'o-', color=STYLE['line'], linewidth=2.5,
            markersize=6, label='Sep–Dec f090 mapping efficiency (scaled)')
    ax.axhline(14, color='red', linestyle='--', linewidth=2,
               label='Baseline (0.7×0.2 = 14%)')
    ax.axhline(16, color='orange', linestyle='--', linewidth=2,
               label='Goal (0.8×0.2 = 16%)')
    vlines(ax)
    finish(ax, 'f090 mapping efficiency', 'Mapping efficiency [%]')
    ax.set_ylim(10, 36)

    ax = axes[1, 2]
    anet = PAGE_ANET * res['anet_ratio']
    ax.plot(t, anet, 'o-', color=STYLE['line'], linewidth=2.5, markersize=6,
            label='Sep–Dec array NET (scaled)')
    ax.axhline(ANET_V3R6[0], color='orange', linestyle='--', linewidth=2,
               label=f'V3r6 baseline ({ANET_V3R6[0]})')
    ax.axhline(ANET_V3R6[1], color='green', linestyle='--', linewidth=2,
               label=f'V3r6 goal ({ANET_V3R6[1]})')
    vlines(ax)
    finish(ax, 'f090 array NET', 'Array NET [µK√s]')
    ax.set_ylim(2.5, 5.0)

    fig.suptitle(f'f090 Noise-Cut Floor Recovery: {TEL} - {VERSION}',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.text(0.5, -0.02,
             '192 Sep–Dec groups (32 obs, i1/i3/i4/i6, 57,764 f090 dets entering noise); '
             'yield, map eff, NET and array NET scale the page values by the sample\'s '
             'change relative to min_noise = 250 (max_noise 900 unchanged)',
             ha='center', va='top', fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'✓ Created: {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    d = load()
    res = compute(d)
    report(d, res)
    plot(res, f'{args.out}/lat_f090_noise_floor_recovery_{VERSION}.png')


if __name__ == '__main__':
    main()
