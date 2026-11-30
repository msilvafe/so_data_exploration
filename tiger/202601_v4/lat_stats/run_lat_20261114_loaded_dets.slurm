#!/bin/bash
#SBATCH --job-name=lat_20261114_loaded_dets
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --account=simonsobs
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu

# Count get_meta-loaded detectors per (obs, wafer, band) for the LAT lat_20261114 archive
# (denominator for the preprocessing-retention and detector-hours figures).

# Set OpenMP threads to match cpus-per-task to prevent oversubscription
export OMP_NUM_THREADS=1

# Configuration
BASE_DIR="${HOME}/repos/iso-lat/quack"
SCRIPT_PATH="/home/ms3067/so_data_exploration/tiger/202601_v4/lat_stats/loaded_dets_lat.py"
VERSION_NUMBER="lat_20261114"

CONTEXT="${BASE_DIR}/contexts/use_this_local_20261114.yaml"
OBS_LIST="${BASE_DIR}/preprocessing/obslist_20261114.txt"

OUTPUT_BASE="/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/${VERSION_NUMBER}"
DB_PATH="${OUTPUT_BASE}/databases/loaded_dets_lat.sqlite"
LOG_DIR="${OUTPUT_BASE}/logs"

if ! cd "${BASE_DIR}"; then
    echo "[$(date)] Failed to cd to base directory: ${BASE_DIR}"
    exit 1
fi

echo "=========================================="
echo "Loaded detectors for LAT"
echo "=========================================="
echo "Context: ${CONTEXT}"
echo "Obs list: ${OBS_LIST}"
echo "Database: ${DB_PATH}"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Nodes: ${SLURM_NNODES}, Tasks: ${SLURM_NTASKS}, CPUs per task: ${SLURM_CPUS_PER_TASK}"
echo "=========================================="

LAUNCH_STR="srun -n ${SLURM_NTASKS} --cpus-per-task=${SLURM_CPUS_PER_TASK} --export=ALL"

echo "Launch string: ${LAUNCH_STR}"

${LAUNCH_STR} python3 "${SCRIPT_PATH}" \
    --context "${CONTEXT}" \
    --obs-list "${OBS_LIST}" \
    --db-path "${DB_PATH}" \
    --nprocs ${SLURM_NTASKS} \
    2>&1 | tee "${LOG_DIR}/loaded_dets_${SLURM_JOB_ID}.log"

PROCESS_STATUS=${PIPESTATUS[0]}

if [ $PROCESS_STATUS -ne 0 ]; then
    echo "[$(date)] Loaded-dets sweep failed with status $PROCESS_STATUS"
    exit $PROCESS_STATUS
fi

echo "[$(date)] Job finished"
ls -lh "${DB_PATH}"
