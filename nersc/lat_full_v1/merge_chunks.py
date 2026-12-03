#!/usr/bin/env python3
"""Merge the per-chunk cuts_stats DBs and noise-aggregation files of the chunked LAT run.

    python merge_chunks.py OUTPUT_BASE VERSION NCHUNKS

DBs: chunks/NN/cuts_stats.sqlite -> databases/cuts_stats_<VERSION>.sqlite (obs + tags tables).
Aggregation: chunks/NN/noise_aggregation_<band>.h5 -> aggregation/noise_aggregation_<band>.h5,
with obs_starts/obs_ends shifted so each entry still points at its own detectors.
Refuses to run unless every chunk has its .done marker.
"""
import os
import sys
import shutil
import sqlite3

import h5py
import numpy as np

base, version, nchunks = sys.argv[1], sys.argv[2], int(sys.argv[3])
chunks = [f"{base}/chunks/{i:02d}" for i in range(nchunks)]
missing = [c for c in chunks if not os.path.exists(f"{c}/done")]
if missing:
    sys.exit(f"not merging, chunks without a done marker: {missing}")

out_db = f"{base}/databases/cuts_stats_{version}.sqlite"
if os.path.exists(out_db):
    sys.exit(f"{out_db} exists; move it aside first")
shutil.copy(f"{chunks[0]}/cuts_stats.sqlite", out_db)
con = sqlite3.connect(out_db)
for c in chunks[1:]:
    con.execute("ATTACH ? AS c", (f"{c}/cuts_stats.sqlite",))
    for t in ("obs", "tags"):
        cols = [r[1] for r in con.execute(f"PRAGMA c.table_info({t})")]
        assert cols == [r[1] for r in con.execute(f"PRAGMA main.table_info({t})")], (c, t)
        q = ", ".join(f"`{x}`" for x in cols)
        con.execute(f"INSERT OR REPLACE INTO main.{t} ({q}) SELECT {q} FROM c.{t}")
    con.commit()
    con.execute("DETACH c")
n, nobs = con.execute("SELECT COUNT(*), COUNT(DISTINCT obs_id) FROM obs").fetchone()
print(f"{out_db}: {n} group rows, {nobs} obs")
con.close()

bands = sorted({f[len("noise_aggregation_"):-3] for c in chunks for f in os.listdir(c)
                if f.startswith("noise_aggregation_") and f.endswith(".h5")})
for band in bands:
    parts = [f"{c}/noise_aggregation_{band}.h5" for c in chunks if os.path.exists(f"{c}/noise_aggregation_{band}.h5")]
    wn, dets, ws, oids, owaf, st, en = [], [], [], [], [], [], []
    off = 0
    for p in parts:
        with h5py.File(p, "r") as f:
            wn.append(f["white_noise"][:]); dets.append(f["det_ids"].asstr()[:]); ws.append(f["wafer_slots"][:])
            oids += list(f["obs_ids"].asstr()[:]); owaf += list(f["obs_wafers"].asstr()[:])
            st.append(f["obs_starts"][:] + off); en.append(f["obs_ends"][:] + off)
            off += len(f["white_noise"])
    out = f"{base}/aggregation/noise_aggregation_{band}.h5"
    dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(out, "w") as f:
        f.create_dataset("white_noise", data=np.concatenate(wn), compression="gzip")
        f.create_dataset("det_ids", data=np.asarray(np.concatenate(dets), dtype=object), dtype=dt, compression="gzip")
        f.create_dataset("wafer_slots", data=np.concatenate(ws), compression="gzip")
        f.create_dataset("obs_ids", data=np.asarray(oids, dtype=object), dtype=dt)
        f.create_dataset("obs_wafers", data=np.asarray(owaf, dtype=object), dtype=dt)
        f.create_dataset("obs_starts", data=np.concatenate(st))
        f.create_dataset("obs_ends", data=np.concatenate(en))
        f.attrs.update(band=band, n_total_dets=off, n_entries=len(oids), n_obs=len(set(oids)),
                       entry_unit="obs_wafer", merged_from=len(parts))
    print(f"{out}: {off} detectors, {len(oids)} groups from {len(parts)} chunk files")
