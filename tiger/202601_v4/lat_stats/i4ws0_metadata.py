"""Metadata-only checks for the LAT i4 ws0 (ufm_mv14) noise-cut loss (data summary 5.3).

Reads the lat_20261114 stats DB, the archive errlog, the obsfiledb, and the
smurf_detset / det_match / det_cal / wafer_info manifests. Loads no TOD.

    python3 i4ws0_metadata.py eras       # per-tune era table for ws0, plus ws1/ws2 controls
    python3 i4ws0_metadata.py onset      # per-obs ws0/ws1/ws2 f150 status, 2025-10-21 12:00 - 10-26
    python3 i4ws0_metadata.py tunes      # i4 tunes; det_match coverage by SMuRF band and bandpass
    python3 i4ws0_metadata.py detcal     # when mv14 SMuRF bands 0-3 leave det_cal
    python3 i4ws0_metadata.py psd        # low-f vs white comparison from the PSD job's summary.csv
"""
import os
import re
import sqlite3
import sys
from collections import Counter

import h5py
import numpy as np
import pandas as pd

Q = "/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data"
DB = f"{Q}/cuts_and_stats/lat_20261114/databases/cuts_stats_lat_20261114.sqlite"
ERRLOG = f"{Q}/preprocessing/lat_20261114/errlog.txt"
PSD_DIR = f"{Q}/cuts_and_stats/lat_20261114/analysis/i4ws0"
MD = "/scratch/gpfs/SIMONSOBS/so/tracked/metadata/lat"
MAN = f"{MD}/manifests"
OBSFILEDB = f"{MD}/lat_obsfiledb_local.sqlite"
OBSDB = f"{MD}/lat_obsdb_240911m_local.sqlite"
SMURF = f"{MAN}/smurf_detsets/v0/smurf_detset_info.h5"
ASSIGN = f"{MAN}/det_match/lat_det_match_260520m/assignment.h5"
WAFER = f"{MAN}/wafer_info/lat_wafer_info_260301r1/wafer_info.h5"
DETCAL = f"{MAN}/det_cal/lat_det_cal_260216m"

ERA = {
    "ufm_mv14_1755143840_tune": "A 08-14 tune",
    "ufm_mv14_1761157180_tune": "B 10-22/10-24 tunes",
    "ufm_mv14_1761326099_tune": "B 10-22/10-24 tunes",
    "ufm_mv14_1761863804_tune": "C 10-30 tune",
}


def parse_errlog():
    hdr = re.compile(r"^[0-9.]+, (obs_\d+_lat([a-z]\d)_\d{3}), \[np\.str_\('(ws\d)'\), "
                     r"np\.str_\('(f\d+)'\)\], (\w+)")
    rows, cur = [], None
    for line in open(ERRLOG):
        m = hdr.match(line)
        if m:
            cur = dict(obs_id=m[1], tube=m[2], ws=m[3], band=m[4], kind=m[5], step=None)
            rows.append(cur)
        elif cur is not None and cur["kind"] == "pipeline_step_error" and line.startswith("\t"):
            cur["step"] = line.split()[0]
            cur = None
    return pd.DataFrame(rows)


def load_i4():
    s = pd.read_sql(
        "select obs_id, wafer ws, band, success, det_0_starting_ndets n0, "
        "det_34_noise_ndets nnoise, noise_T_white_noise_q50 q50 from obs where obs_id like '%lati4%'",
        sqlite3.connect(DB))
    e = parse_errlog()
    e = e[e.tube == "i4"][["obs_id", "ws", "band", "kind", "step"]]
    d = s.merge(e, on=["obs_id", "ws", "band"], how="left")
    d["date"] = pd.to_datetime(d.obs_id.str.split("_").str[1].astype(int), unit="s")
    d["noisefail"] = d.step.eq("noise")
    return d[d.date >= "2025-09-01"]


def eras():
    d = load_i4()
    ds = pd.read_sql("select distinct obs_id, detset from files where detset like 'ufm_mv14%' "
                     "and obs_id like '%lati4%'", sqlite3.connect(OBSFILEDB))
    x = d[d.ws == "ws0"].merge(ds, on="obs_id", how="left")
    x["era"] = x.detset.map(ERA)
    print("ws0 groups without an mv14 detset:", int(x.detset.isna().sum()))
    for band in ["f150", "f090"]:
        y = x[x.band == band]
        ok = y[y.success == 1]
        g = y.groupby("era").agg(first=("date", "min"), last=("date", "max"), groups=("obs_id", "size"),
                                 archived=("success", "sum"), noise=("noisefail", "sum"),
                                 other_step=("step", lambda v: (v.notna() & (v != "noise")).sum()))
        g["archived_%"] = 100 * g.archived / g.groups
        g = g.join(ok.groupby("era").agg(n0=("n0", "median"), kept_mean=("nnoise", "mean"),
                                         NET=("q50", lambda v: 1e6 * v.mean() / np.sqrt(2))))
        print(band)
        print(g.round({"archived_%": 1, "kept_mean": 1, "NET": 1}).to_string())
        print("  other steps:", y[y.step.notna() & (y.step != "noise")].groupby(["era", "step"]).size().to_dict())
    edges = [pd.Timestamp("2025-09-01"), pd.Timestamp("2025-10-22 16:00"), pd.Timestamp("2025-10-31"),
             pd.Timestamp("2025-12-13")]
    d["era"] = pd.cut(d.date, edges, labels=["A", "B", "C"])
    for band in ["f150", "f090"]:
        y = d[(d.band == band) & (d.ws != "ws0")]
        ok = y[y.success == 1]
        g = y.groupby(["era", "ws"], observed=True).agg(groups=("obs_id", "size"), archived=("success", "sum"),
                                                        noise=("noisefail", "sum"))
        g = g.join(ok.groupby(["era", "ws"], observed=True).agg(
            n0=("n0", "median"), kept_mean=("nnoise", "mean"), NET=("q50", lambda v: 1e6 * v.mean() / np.sqrt(2))))
        print(band, "ws1/ws2 controls (same calendar eras)")
        print(g.round(1).to_string())


def onset():
    d = load_i4()
    x = d[(d.band == "f150") & (d.date >= "2025-10-21 12:00") & (d.date < "2025-10-26")].copy()
    x["stat"] = x.step.fillna(x.kind).fillna("ok")
    x["cell"] = [f"ok n0={a:.0f} keep={b:.0f} wn={1e6 * c:.0f}" if s == "ok" else s
                 for s, a, b, c in zip(x.stat, x.n0, x.nnoise, x.q50)]
    print(x.pivot_table(index="date", columns="ws", values="cell", aggfunc="first").to_string())


def tunes():
    print(pd.read_sql("select distinct detset from files where obs_id like '%lati4%' "
                      "and obs_id > 'obs_1760' and obs_id < 'obs_1766'", sqlite3.connect(OBSFILEDB)).to_string())
    S, A = h5py.File(SMURF, "r"), h5py.File(ASSIGN, "r")
    W = h5py.File(WAFER, "r")["ufm_mv14"][()]
    bp = dict(zip(W["dets:det_id"].astype(str), W["dets:wafer.bandpass"].astype(str)))
    for k in ["ufm_mv14_1755143840_tune", "ufm_mv14_1761157180_tune", "ufm_mv14_1761326099_tune",
              "ufm_mv14_1761863804_tune", "ufm_mv14_1765831652_tune"]:
        s = S[k][()]
        sb = dict(zip(s["dets:readout_id"].astype(str), s["dets:smurf.band"]))
        a = A[k][()]
        rid, did = a["dets:readout_id"].astype(str), a["dets:det_id"].astype(str)
        matched = ~np.char.startswith(did, "NO_MATCH")
        half = lambda r: "b0-3" if sb[r] <= 3 else "b4-7"
        opt = Counter((bp[d], half(r)) for r, d in zip(rid, did) if bp.get(d) in ("f090", "f150"))
        print(f"{k}: smurf detset {len(s)} chans {dict(sorted(Counter(map(int, s['dets:smurf.band'])).items()))}; "
              f"det_match {len(a)} chans, {int(matched.sum())} matched; "
              f"by half {dict(sorted(Counter(half(r) for r in rid).items()))}; optical {dict(sorted(opt.items()))}")


def detcal():
    db = sqlite3.connect(f"{DETCAL}/det_cal_local.sqlite")
    obs = [r[0] for r in sqlite3.connect(OBSDB).execute(
        "select obs_id from obs where tube_slot='i4' and subtype='cmb' and wafer_slots_list like '%ws0%' "
        "and timestamp between 1761000000 and 1765600000 order by timestamp")]
    S = h5py.File(SMURF, "r")
    sb = {}  # readout_id -> SMuRF band, over every mv14 tune used in the period
    for k in ERA:
        s = S[k][()]
        sb.update(zip(s["dets:readout_id"].astype(str), s["dets:smurf.band"]))
    files, prev = {}, None
    for o in obs:
        r = db.execute("select f.name, m.dataset from map m join files f on f.id=m.file_id "
                       "where m.`obs:obs_id`=?", (o,)).fetchone()
        if r is None:
            continue
        files.setdefault(r[0], h5py.File(os.path.join(DETCAL, r[0]), "r"))
        a = files[r[0]][r[1]][()]
        rid = a["dets:readout_id"].astype(str)
        b = np.array([sb.get(x, -1) for x in rid])
        mv14 = b >= 0
        lo = mv14 & (b >= 0) & (b <= 3)
        state = (int(mv14.sum()) > 0, int(lo.sum()) > 0)
        if state != prev:
            t = pd.Timestamp(int(o.split("_")[1]), unit="s")
            print(t, o, "mv14 chans:", int(mv14.sum()), "bands 0-3:", int(lo.sum()),
                  "finite phase_to_pW in 0-3:", int((lo & np.isfinite(a["phase_to_pW"])).sum()))
            prev = state


def psd():
    d = pd.read_csv(os.path.join(PSD_DIR, "summary.csv"))
    rows = []
    for o, g in d[d.band == "f150"].groupby("obs_id"):
        r = {"obs_id": o, "note": g.note.iloc[0][:30]}
        for ws in ["ws0", "ws1"]:
            h = g[g.ws == ws]
            if h.empty or np.isnan(h.wn_uK_b47.iloc[0]):
                continue
            wn = h.wn_uK_b47.iloc[0]
            r[f"{ws}_wn"] = wn
            r[f"{ws}_asd0.1"] = wn * np.sqrt(h.P01_over_white_b47.iloc[0])
        rows.append(r)
    x = pd.DataFrame(rows)
    x["white ws0/ws1"] = x.ws0_wn / x.ws1_wn
    x["0.1Hz ws0/ws1"] = x["ws0_asd0.1"] / x["ws1_asd0.1"]
    pd.set_option("display.width", 200)
    print("f150, SMuRF bands 4-7, median ASD [uK/sqrt(Hz)]")
    print(x.round(2).to_string())


if __name__ == "__main__":
    {"eras": eras, "onset": onset, "tunes": tunes, "detcal": detcal, "psd": psd}[sys.argv[1]]()
