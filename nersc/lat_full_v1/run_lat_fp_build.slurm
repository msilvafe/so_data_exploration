#!/bin/bash
#SBATCH --job-name=lat-fp-build
#SBATCH --account=mp107b
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=01:30:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu
#SBATCH --output=/global/cfs/cdirs/sobs/users/msilvafe/shared_files/quack_data/lat_20261130/analysis/fp_maps/%x_%j.log
# Per LAT tube: detector-hours, loaded days and cut-step counts per detector for the focal-plane map page
# (LAT full/v1 archive, lat_20261130 run). The pool works per archive data file (114 files, 309,394 groups),
# so up to 114 workers are busy. Fits one node well under 4 h, so it is run on the interactive QOS (starts at once):
#   srun -A mp107b -C cpu -q interactive -N 1 -n 1 -c 128 -t 01:30:00 -J lat-fp-build bash run_lat_fp_build.slurm > <fp_maps>/<log> 2>&1 Scale: on tiger 75,493 groups took 4 min on 32 CPUs (job 5274714, 5.8 GB max RSS).
set -euo pipefail
module load soconda/20260812_0.2.5
export OMP_NUM_THREADS=1
REPO=/global/u1/m/msilvafe/repos/so_data_exploration
echo "[$(date -u)] job ${SLURM_JOB_ID:-none}  repo: $(git -C ${REPO} rev-parse --short HEAD) $(git -C ${REPO} status --porcelain | wc -l) uncommitted"
cd "${REPO}/tiger/202601_v4/lat_stats"
python3 lat_fp_build.py --config "${REPO}/nersc/lat_full_v1/lat_fp_full_v1.yaml" --nproc 114
echo "[$(date -u)] done"; ls -lh /global/cfs/cdirs/sobs/users/msilvafe/shared_files/quack_data/lat_20261130/analysis/fp_maps
