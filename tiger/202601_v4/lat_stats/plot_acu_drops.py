"""Figure for the LAT acu_drop_flags write-up (section 5.2).

Reads the ACU arrays saved by acu_drops_diagnose.py for obs_1764068815_lati4_111 and
shows the single 55 ms ACU gap against the flag range stored in the lat_20261114
archive (n_dets x 200 samples each side) and the intended 200-sample buffer.
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ANA = '/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/lat_20261114/analysis'
OBS = 'obs_1764068815_lati4_111'
FS = 200.0
GAP = (501272, 501284)                 # book flag_az_enc samples (from the npz)
GROUPS = [('ws0 f090', 166), ('ws0 f150', 276), ('ws1 f150', 716), ('ws2 f090', 817)]
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE = '#2a78d6', '#eb6834'

d = np.load(f'{ANA}/acu_drops/{OBS}_acu.npz')
t, ht, haz = d['t'], d['ht'], d['haz']
N = len(t)
t0 = t[0]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), gridspec_kw={'height_ratios': [1.25, 1]})
for ax in (ax1, ax2):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)

# Panel 1: whole observation, archived flag range per group as bars under the az trace
m = (ht >= t[0]) & (ht <= t[-1])
ax1.plot((ht[m] - t0) / 60, haz[m], color=INK2, lw=0.6)
lo = haz[m].min()
for i, (lab, n) in enumerate(GROUPS):
    a, b = max(0, GAP[0] - 200 * n), min(N, GAP[1] + 200 * n)
    y = lo - 12 - 12 * i
    ax1.plot([(t[a] - t0) / 60, (t[b - 1] - t0) / 60], [y, y], color=ORANGE, lw=5,
             solid_capstyle='butt')
    ax1.text((t[a] - t0) / 60 - 0.4, y, f'{lab} ({n} dets): {100 * (b - a) / N:.0f}%',
             ha='right', va='center', fontsize=8.5, color=INK)
ax1.axvline((t[GAP[0]] - t0) / 60, color=BLUE, lw=1.2)
ax1.text((t[GAP[0]] - t0) / 60 + 0.4, haz[m].max(), 'real ACU gap: 55 ms\nintended flag: 412 samples (2.1 s)',
         color=INK, fontsize=8.5, va='top')
ax1.set_xlim(-1, (t[-1] - t0) / 60 + 1)
ax1.set_ylim(lo - 12 * len(GROUPS) - 6, haz[m].max() + 4)
ax1.set_ylabel('Azimuth [deg]', color=INK2, fontsize=9)
ax1.set_xlabel(f'Minutes since {OBS} start', color=INK2, fontsize=9)
ax1.set_title('Stored acu_drop_flags range (orange) grows with detector count: '
              r'gap $\pm$ 200 $\times$ n_dets samples', color=INK, fontsize=10, loc='left')

# Panel 2: zoom on the gap, ACU samples and the intended 200-sample buffer
tg = t[GAP[0]]
z = (ht > tg - 1.5) & (ht < tg + 1.5)
ax2.axvspan(t[GAP[0] - 200] - tg, t[GAP[1] + 199] - tg, color=BLUE, alpha=0.12, lw=0)
ax2.plot(ht[z] - tg, haz[z], 'o', ms=2.2, color=INK2)
ax2.text(t[GAP[0] - 200] - tg + 0.03, haz[z].max(), 'intended flag\n(gap + 200 samples each side)',
         color=INK, fontsize=8.5, va='top')
ax2.set_xlabel('Seconds from gap', color=INK2, fontsize=9)
ax2.set_ylabel('Azimuth [deg]', color=INK2, fontsize=9)
ax2.set_title('Raw acu_udp_stream around the gap: 200 Hz, 10 samples missing',
              color=INK, fontsize=10, loc='left')

fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else f'{ANA}/figures/FIG_lat_acu_drops_buffer_bug.png'
fig.savefig(out, dpi=150, facecolor='#fcfcfb')
print(out)
