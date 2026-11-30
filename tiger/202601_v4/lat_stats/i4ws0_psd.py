"""Per-detector noise of LAT i4 ws0 (ufm_mv14) across the 2025-10-22 onset.

Runs the lat_20261114 preprocess pipeline on selected (obs, wafer_slot, band)
groups with the `select` of the `noise` step removed, so every detector that
reaches the noise step is kept. Saves, per group, the per-detector white noise
(K_cmb/sqrt(Hz)), SMuRF band, calibration factors and the PSDs, then writes a
summary table.

Usage:
    python3 i4ws0_psd.py OUTDIR [--nproc N]
"""
import os

# pixell (imported by sotodlib.preprocess) otherwise imports mpi4py.MPI, which
# calls MPI_Init; under srun this Open MPI has no SLURM PMI and every worker
# aborts. This driver uses a ProcessPoolExecutor and needs no MPI.
os.environ["DISABLE_MPI"] = "true"
# Other lazily imported modules still call MPI_Init inside the workers. Drop
# the srun/PMI variables so Open MPI does a plain singleton init instead.
for _k in list(os.environ):
    if _k.startswith(("SLURM_", "PMI_", "PMIX_", "OMPI_")):
        del os.environ[_k]

import argparse
import copy
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

CONFIG = "/home/ms3067/repos/iso-lat/quack/preprocessing/preprocessing_config_20261114.yaml"
DATA_PREFIX = "/scratch/gpfs/SIMONSOBS/so/tracked/data/"

# Chosen from the lat_20261114 stats DB / errlog (status of the ws0 f150 group):
OBS = [
    ("obs_1757981280_lati4_101", "pre: 08-14 tune, ok (583 dets)"),
    ("obs_1758756216_lati4_111", "pre: 08-14 tune, ok but 4 dets"),
    ("obs_1761062816_lati4_111", "pre: 08-14 tune, ok (520)"),
    ("obs_1761067948_lati4_111", "pre: 08-14 tune, ok but 23 dets"),
    ("obs_1761123759_lati4_111", "pre: 08-14 tune, ok (542)"),
    ("obs_1761167135_lati4_111", "post: 10-22 tune, noise fail"),
    ("obs_1761184553_lati4_111", "post: 10-22 tune, noise fail"),
    ("obs_1761427457_lati4_111", "post: 10-24 tune, noise fail"),
    ("obs_1761448231_lati4_111", "post: 10-24 tune, noise fail"),
    ("obs_1764013448_lati4_111", "post: 10-30 tune, ok (203)"),
    ("obs_1764923837_lati4_111", "post: 10-30 tune, noise fail"),
]
GROUPS = [("ws0", "f150"), ("ws0", "f090"), ("ws1", "f150"), ("ws2", "f150")]


def run_group(args):
    obs_id, ws, band, outdir = args
    from sotodlib import core
    from sotodlib.preprocess import Pipeline

    tag = f"{obs_id}_{ws}_{band}"
    fout = os.path.join(outdir, tag + ".npz")
    if os.path.exists(fout):
        return tag, "exists"
    cfg = yaml.safe_load(open(CONFIG))
    cfg["plot_dir"] = os.path.join(outdir, "plots")
    pipe_cfg = copy.deepcopy(cfg["process_pipe"])
    for step in pipe_cfg:
        if step["name"] == "noise":
            step.pop("select", None)
    try:
        ctx = core.Context(cfg["context_file"])
        # obsfiledb file names are relative (lati4/obs/...); by default they
        # resolve against the metadata dir, but the books live under DATA_PREFIX.
        ctx.obsfiledb.prefix = DATA_PREFIX
        meta = ctx.get_meta(obs_id, dets={"wafer_slot": ws, "wafer.bandpass": band})
        if meta.dets.count == 0:
            return tag, "no dets in meta"
        aman = ctx.get_obs(meta)
        n0 = aman.dets.count
        pipe = Pipeline(pipe_cfg, plot_dir=cfg["plot_dir"])
        full, success = pipe.run(aman)
        if aman.dets.count == 0:
            np.savez(fout, n0=n0, success=success, n=0)
            return tag, f"all cut at {success}"
        dets = aman.dets.vals
        idx = np.array([list(full.dets.vals).index(d) for d in dets])
        wn = np.asarray(full.noiseT.white_noise)[idx]
        psd = aman.psdT
        np.savez_compressed(
            fout,
            n0=n0, success=success, n=len(dets),
            dets=dets,
            smurf_band=np.asarray(aman.det_info.smurf.band),
            wn=wn,
            phase_to_pW=np.asarray(aman.det_cal.phase_to_pW),
            r_frac=np.asarray(aman.det_cal.r_frac),
            tau_eff=np.asarray(aman.det_cal.tau_eff),
            abscal=np.asarray(aman.abscal.abscal_cmb),
            relcal=np.asarray(aman.relcal.rel_factor),
            freqs=np.asarray(psd.freqs),
            Pxx=np.asarray(psd.Pxx, dtype=np.float32),
        )
        return tag, f"ok {len(dets)} dets (n0={n0}, last step {success})"
    except Exception:
        return tag, "ERROR " + traceback.format_exc(limit=3)


def summarize(outdir):
    import pandas as pd
    lim = {"f090": (250e-6, 900e-6), "f150": (250e-6, 900e-6)}
    rows = []
    for obs_id, note in OBS:
        for ws, band in GROUPS:
            f = os.path.join(outdir, f"{obs_id}_{ws}_{band}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f, allow_pickle=True)
            r = dict(obs_id=obs_id, note=note, ws=ws, band=band, n0=int(z["n0"]),
                     n_in=int(z["n"]))
            if int(z["n"]) == 0:
                r["last"] = str(z["success"])
                rows.append(r)
                continue
            lo, hi = lim[band]
            wn, sb = z["wn"], z["smurf_band"]
            cal = z["abscal"] * z["relcal"]
            fr, P = z["freqs"], z["Pxx"]
            for lab, m in [("all", np.ones_like(wn, bool)), ("b03", sb <= 3), ("b47", sb >= 4)]:
                if m.sum() == 0:
                    continue
                r[f"n_{lab}"] = int(m.sum())
                r[f"wn_uK_{lab}"] = 1e6 * np.nanmedian(wn[m])
                r[f"wn_aW_{lab}"] = 1e6 * np.nanmedian(wn[m] / cal[m])  # K -> pW via abscal*relcal; pW -> aW
                r[f"fhi_{lab}"] = np.mean(wn[m] > hi)
                r[f"flo_{lab}"] = np.mean(wn[m] < lo)
                mp = np.nanmedian(P[m], axis=0)
                wl = np.nanmedian(mp[(fr > 10) & (fr < 20)])
                r[f"P01_over_white_{lab}"] = np.nanmedian(mp[(fr > 0.08) & (fr < 0.12)]) / wl
                r[f"P1_over_white_{lab}"] = np.nanmedian(mp[(fr > 0.9) & (fr < 1.1)]) / wl
                # narrow lines: bins > 5x a 2 Hz running median, 0.5-40 Hz
                k = int(2.0 / (fr[1] - fr[0])) | 1
                pad = np.pad(mp, k // 2, mode="edge")
                run = np.array([np.median(pad[i:i + k]) for i in range(len(mp))])
                sel = (fr > 0.5) & (fr < 40) & (mp > 5 * run)
                r[f"lines_{lab}"] = ",".join(f"{v:.2f}" for v in fr[sel][:8])
            r["abscal_med"] = float(np.nanmedian(z["abscal"]))
            r["relcal_med"] = float(np.nanmedian(z["relcal"]))
            r["p2pW_med"] = float(np.nanmedian(np.abs(z["phase_to_pW"])))
            r["rfrac_med"] = float(np.nanmedian(z["r_frac"]))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(df.round(3).to_string())


def plot(outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey="row")
    for j, band in enumerate(["f150", "f090"]):
        for i, half in enumerate(["b03", "b47"]):
            ax = axes[i, j]
            for obs_id, note in OBS:
                f = os.path.join(outdir, f"{obs_id}_ws0_{band}.npz")
                if not os.path.exists(f):
                    continue
                z = np.load(f, allow_pickle=True)
                if int(z["n"]) == 0:
                    continue
                m = (z["smurf_band"] <= 3) if half == "b03" else (z["smurf_band"] >= 4)
                if m.sum() < 5:
                    continue
                ls = "-" if note.startswith("pre") else "--"
                ax.loglog(z["freqs"], np.sqrt(np.nanmedian(z["Pxx"][m], axis=0)) * 1e6, ls, lw=0.8,
                          label=f"{obs_id.split('_')[1]} {note} (n={m.sum()})")
            ax.axhline(900, color="k", lw=0.5)
            ax.axhline(250, color="k", lw=0.5)
            ax.set_title(f"i4 ws0 (mv14) {band}, SMuRF bands {'0-3' if half == 'b03' else '4-7'}")
            ax.set_xlabel("f [Hz]")
            ax.set_ylabel("median ASD [uK_cmb/sqrt(Hz)]")
            ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "i4ws0_median_asd.png"), dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--nproc", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    jobs = [(o, ws, b, a.outdir) for o, _ in OBS for ws, b in GROUPS]
    with ProcessPoolExecutor(a.nproc) as ex:
        for tag, msg in ex.map(run_group, jobs):
            print(tag, msg, flush=True)
    summarize(a.outdir)
    plot(a.outdir)
