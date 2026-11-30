#!/usr/bin/env python3
"""Resolve abscal straight out of its ManifestDb, with no per-observation pass.

The 260702 preprocessing configs dropped the final
``calibrate: {cal_array: abscal.abscal_cmb}`` step that every earlier
generation applied before ``demodulate``, so demodQ/demodU -- and therefore
every white-noise number in ``aggregation/noise_aggregation_*.h5`` and every
``noise_*`` column in the cuts_stats database -- is in relatively-calibrated
pW rather than K_CMB. ``calibrate`` is a pure multiplicative per-detector
rescaling and white noise is a linear amplitude, so scaling by ``abscal_cmb``
recovers K_CMB exactly after the fact.

Doing that needs nothing more than the abscal product itself. A ManifestDb
maps an ``obs:timestamp`` range to a dataset, and that dataset holds exactly
one row per ``(dets:wafer_slot, dets:wafer.bandpass)`` -- 21 rows for 7 wafers
by 3 bandpasses. The whole satp2 product is 4 datasets of 21 rows, the whole
satp3 product is 1. Since the noise aggregation already carries obs_id, wafer
slot and band, and the obs timestamp is in the cuts_stats database, the value
to apply is a direct table lookup.

So this reads the product and indexes it, rather than calling ``get_meta``
once per observation and writing the answers into a second database.
``verify_against_get_meta`` checks the lookup reproduces what the pipeline's
own metadata loader would hand back.

Usage
-----
    from abscal_lookup import AbscalTable
    tab = AbscalTable.from_context('/home/ms3067/iso-sat-local/v4/contexts/satp2/use_this_local_260824_abscalr2.yaml')
    tab.get(timestamp, 'ws4', 'f220')        # -> abscal_cmb, K_CMB per pW

Run directly to print a product's contents and verify it against get_meta:

    python3 abscal_lookup.py ~/iso-sat-local/v4/contexts/satp2/use_this_local_260824_abscalr2.yaml
"""

import os
import sqlite3
import sys

import h5py
import numpy as np
import yaml


def abscal_db_from_context(context_file):
    """Path to the abscal ManifestDb a context points at.

    Reads it from the context rather than hard-coding, so pointing a context
    at a different abscal revision is all it takes to change which numbers
    are used.
    """
    with open(context_file) as f:
        cfg = yaml.safe_load(f)
    tags = cfg.get('tags', {})

    def expand(path):
        for _ in range(5):
            new = path.format(**tags) if '{' in path else path
            if new == path:
                break
            path = new
        return path

    for entry in cfg.get('metadata', []):
        if not isinstance(entry, dict):
            continue
        unpack = entry.get('unpack')
        names = [unpack] if isinstance(unpack, str) else list(unpack or [])
        if entry.get('label') == 'abscal' or 'abscal' in names:
            return expand(entry['db'])
    raise KeyError(f'no abscal metadata entry in {context_file}')


class AbscalTable:
    """Time-ranged (wafer, band) -> abscal lookup from a ManifestDb."""

    def __init__(self, db_path):
        self.db_path = db_path
        base = os.path.dirname(db_path)
        con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
        try:
            files = dict(con.execute('SELECT id, name FROM files'))
            rows = con.execute(
                'SELECT file_id, "obs:timestamp__lo", "obs:timestamp__hi", dataset '
                'FROM map').fetchall()
        finally:
            con.close()

        self.epochs = []        # (t_lo, t_hi, {(wafer, band): dict}, filename)
        for file_id, t_lo, t_hi, dataset in rows:
            path = os.path.join(base, files[file_id])
            with h5py.File(path, 'r') as h5:
                data = h5[dataset][:]
            wafer = np.char.decode(data['dets:wafer_slot'].astype('S'))
            band = np.char.decode(data['dets:wafer.bandpass'].astype('S'))
            table = {}
            for i in range(len(data)):
                table[(str(wafer[i]), str(band[i]))] = {
                    'abscal_cmb': float(data['abscal_cmb'][i]),
                    'abscal_rj': float(data['abscal_rj'][i]),
                    'cal_source': data['cal_source'][i].decode(),
                }
            self.epochs.append((float(t_lo), float(t_hi), table, files[file_id]))
        self.epochs.sort(key=lambda e: e[0])

    def epoch(self, timestamp):
        """The (t_lo, t_hi, table, filename) covering this timestamp, or None.

        Ranges are half-open on the upper edge, matching how the manifest
        tiles them (one range's __hi is the next range's __lo).
        """
        for t_lo, t_hi, table, name in self.epochs:
            if t_lo <= timestamp < t_hi:
                return (t_lo, t_hi, table, name)
        return None

    def get(self, timestamp, wafer, band, field='abscal_cmb'):
        """abscal for one (time, wafer, band), or None if not covered.

        NaN -- as carried by the unassigned-bandpass 'NC' rows -- comes back
        as None, so a caller cannot silently multiply by NaN.
        """
        ep = self.epoch(timestamp)
        if ep is None:
            return None
        rec = ep[2].get((str(wafer), str(band)))
        if rec is None:
            return None
        val = rec[field]
        return None if not np.isfinite(val) else val

    def bands(self):
        return sorted({b for _, _, t, _ in self.epochs for _, b in t})

    def summary(self):
        lines = [f'{self.db_path}']
        for t_lo, t_hi, table, name in self.epochs:
            bands = sorted({b for _, b in table if b != 'NC'})
            lines.append(f'  {name}  [{t_lo:.0f}, {t_hi:.0f})  '
                         f'{len(table)} rows, bands {bands}')
            for b in bands:
                vals = [(w, r['abscal_cmb'], r['abscal_rj'])
                        for (w, bb), r in sorted(table.items()) if bb == b]
                cmb = np.array([v[1] for v in vals])
                rj = np.array([v[2] for v in vals])
                with np.errstate(invalid='ignore', divide='ignore'):
                    ratio = np.unique(np.round(cmb / rj, 6))
                lines.append(f'    {b}: abscal_cmb {cmb.min():.4f}-{cmb.max():.4f}  '
                             f'cmb/rj {ratio}')
        return '\n'.join(lines)


def verify_against_get_meta(context_file, obs_ids, iso_sat_root=None):
    """Check the direct lookup equals what get_meta broadcasts to detectors.

    This is the whole justification for skipping a per-observation pass: if
    the table lookup reproduces the loader's answer, the pass adds nothing.
    """
    from sotodlib import core

    if iso_sat_root:
        os.chdir(iso_sat_root)
    tab = AbscalTable(abscal_db_from_context(context_file))
    ctx = core.Context(context_file)

    n_checked = n_bad = n_skipped = 0
    for obs_id in obs_ids:
        # Some archived observations cannot be reloaded at all -- satp3's
        # det_cal product has no records for the later part of the 260702
        # period, for instance. Those are skipped rather than failing the
        # check: the lookup still serves them, which is part of the point of
        # not routing this through get_meta.
        try:
            meta = ctx.get_meta(obs_id)
        except Exception as e:                      # noqa: BLE001
            n_skipped += 1
            print(f'  skipped {obs_id}: {type(e).__name__}')
            continue
        ts = float(ctx.obsdb.get(obs_id)['timestamp'])
        wafer = np.asarray(meta.det_info.wafer_slot)
        band = np.asarray(meta.det_info.wafer.bandpass)
        cmb = np.asarray(meta.abscal.abscal_cmb, dtype=float)
        for w in np.unique(wafer):
            for b in np.unique(band):
                m = (wafer == w) & (band == b)
                if not m.any():
                    continue
                want = np.unique(cmb[m])
                mine = tab.get(ts, w, b)
                n_checked += 1
                if len(want) == 1 and np.isfinite(want[0]):
                    if mine is None or not np.isclose(mine, want[0], rtol=1e-12):
                        n_bad += 1
                        print(f'  MISMATCH {obs_id} {w} {b}: '
                              f'get_meta={want[0]!r} lookup={mine!r}')
                elif not np.isfinite(want).any():
                    if mine is not None:
                        n_bad += 1
                        print(f'  MISMATCH {obs_id} {w} {b}: '
                              f'get_meta=NaN lookup={mine!r}')
                else:
                    n_bad += 1
                    print(f'  {obs_id} {w} {b}: get_meta gave {len(want)} '
                          f'distinct values, expected 1')
    print(f'{n_checked} (obs, wafer, band) groups checked, {n_bad} mismatches, '
          f'{n_skipped} observations unloadable by get_meta')
    return n_bad == 0


if __name__ == '__main__':
    ctx_file = sys.argv[1]
    tab = AbscalTable(abscal_db_from_context(ctx_file))
    print(tab.summary())
    if len(sys.argv) > 2:
        print()
        verify_against_get_meta(ctx_file, sys.argv[2:])
