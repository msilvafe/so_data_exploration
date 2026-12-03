#!/bin/bash
#SBATCH --job-name=lat_20261130_loaded_dets
#SBATCH --account=mp107b
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu
#SBATCH --output=/global/cfs/cdirs/sobs/users/msilvafe/shared_files/quack_data/lat_20261130/cuts_and_stats/logs/%x_%j.log

# get_meta-loaded detector counts per (obs, wafer_slot, band): yield denominator.
# Overridable: OBS_LIST, OUTPUT_BASE, NTASKS
set -uo pipefail
module load soconda/20260812_0.2.5
export OMP_NUM_THREADS=1
export TMPDIR=/global/cfs/cdirs/sobs/users/msilvafe/tmp/lat_20261130

REPO=/global/u1/m/msilvafe/repos/so_data_exploration
VERSION=lat_20261130
CONTEXT=/global/cfs/cdirs/sobs/lat-iso/full/v1/contexts/use_this_261119.yaml
OUTPUT_BASE=${OUTPUT_BASE:-/global/cfs/cdirs/sobs/users/msilvafe/shared_files/quack_data/${VERSION}/cuts_and_stats}
OBS_LIST=${OBS_LIST:-/global/cfs/cdirs/sobs/users/msilvafe/shared_files/quack_data/${VERSION}/obslist_${VERSION}.txt}
NTASKS=${NTASKS:-${SLURM_NTASKS}}
DB_PATH=${OUTPUT_BASE}/databases/loaded_dets_${VERSION}.sqlite
mkdir -p "${OUTPUT_BASE}/databases" "${OUTPUT_BASE}/logs" "${TMPDIR}"
echo "[$(date -u)] loaded dets: job ${SLURM_JOB_ID:-none}, ${NTASKS} tasks; context ${CONTEXT}; obs ${OBS_LIST}; db ${DB_PATH}"
echo "sotodlib: $(python -c 'import sotodlib; print(sotodlib.__version__, sotodlib.__file__)')"

cd "${REPO}"
srun -n ${NTASKS} --cpus-per-task=${SLURM_CPUS_PER_TASK:-2} --cpu-bind=cores --export=ALL \
  python3 "${REPO}/tiger/202601_v4/lat_stats/loaded_dets_lat.py" \
    --context "${CONTEXT}" --obs-list "${OBS_LIST}" --db-path "${DB_PATH}" --nprocs ${NTASKS} \
    2>&1 | tee "${OUTPUT_BASE}/logs/loaded_dets_${SLURM_JOB_ID:-local}.log"
status=${PIPESTATUS[0]}
echo "[$(date -u)] exit ${status}"; ls -lh "${DB_PATH}"
exit ${status}
