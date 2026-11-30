#!/bin/bash
#SBATCH --job-name=lat_20261114_acudropbug_cuts_stats
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --account=simonsobs
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu

# Run cuts and stats for the LAT lat_20261114_acudropbug archive (buffer-fix re-run of 2025-10-24 to 2025-12-12) using sotodlib get_exec_env (MPI/process-pool)
# Single-layer archive: no proc config. LAT tubes have 3 wafer slots, so wafers come from obsdb.

# Set OpenMP threads to match cpus-per-task to prevent oversubscription
export OMP_NUM_THREADS=1

# Configuration
BASE_DIR="${HOME}/repos/iso-lat/quack"
SCRIPT_PATH="/home/ms3067/so_data_exploration/track_cuts_and_stats_parallel.py"
TEL_TAG="lat"

# Config and observation list paths
INIT_CONFIG="${BASE_DIR}/preprocessing/preprocessing_config_20261114_acudropbug.yaml"
OBS_LIST="${BASE_DIR}/preprocessing/obslist_20261114_acudropbug.txt"

# Derive version number from the config name:
#   preprocessing_config_20261114_acudropbug.yaml -> lat_20261114_acudropbug
CONFIG_BASENAME="$(basename "${INIT_CONFIG}")"
DATE_TAG="${CONFIG_BASENAME#preprocessing_config_}"
DATE_TAG="${DATE_TAG%.yaml}"
VERSION_NUMBER="${TEL_TAG}_${DATE_TAG}"

OUTPUT_BASE="/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/${VERSION_NUMBER}"
DB_DIR="${OUTPUT_BASE}/databases"
AGG_DIR="${OUTPUT_BASE}/aggregation"
LOG_DIR="${OUTPUT_BASE}/logs"
DB_PATH="${DB_DIR}/cuts_stats_${VERSION_NUMBER}.sqlite"

# Create output directories
mkdir -p "${DB_DIR}" "${AGG_DIR}" "${LOG_DIR}"

if ! cd "${BASE_DIR}"; then
    echo "[$(date)] Failed to cd to base directory: ${BASE_DIR}"
    exit 1
fi

echo "=========================================="
echo "Cuts and stats for LAT"
echo "=========================================="
echo "Version number: ${VERSION_NUMBER}"
echo "Run base directory: ${BASE_DIR}"
echo "Output base: ${OUTPUT_BASE}"
echo "Database: ${DB_PATH}"
echo "Aggregation: ${AGG_DIR}"
echo "Log directory: ${LOG_DIR}"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Nodes: ${SLURM_NNODES}, Tasks: ${SLURM_NTASKS}, CPUs per task: ${SLURM_CPUS_PER_TASK}"
echo "=========================================="

# Start processing
echo "[$(date)] Starting get_exec_env-based parallel processing..."
echo "Allocated: ${SLURM_NNODES} node(s), ${SLURM_CPUS_ON_NODE} CPUs"

LAUNCH_STR="srun -n ${SLURM_NTASKS} --cpus-per-task=${SLURM_CPUS_PER_TASK} --export=ALL"

echo "Launch string: ${LAUNCH_STR}"

${LAUNCH_STR} python3 "${SCRIPT_PATH}" \
    --init-config "${INIT_CONFIG}" \
    --obs-list "${OBS_LIST}" \
    --db-path "${DB_PATH}" \
    --wafers-from-obsdb \
    --batch-size 100 \
    --verbosity 1 \
    --nprocs ${SLURM_NTASKS} \
    --aggregate-noise T \
    --aggregate-output "${AGG_DIR}/noise_aggregation" \
    2>&1 | tee "${LOG_DIR}/processing_${SLURM_JOB_ID}.log"

PROCESS_STATUS=${PIPESTATUS[0]}

if [ $PROCESS_STATUS -ne 0 ]; then
    echo "[$(date)] Main processing failed with status $PROCESS_STATUS"
    exit $PROCESS_STATUS
fi

echo "[$(date)] Processing completed successfully"

# Final summary
echo "=========================================="
echo "Cuts and stats complete"
echo "=========================================="
echo "Database: ${DB_PATH}"
ls -lh "${DB_PATH}"
echo ""
echo "Aggregation files:"
ls -lh "${AGG_DIR}"/*.h5 2>/dev/null || echo "No HDF5 files generated"
echo ""
echo "Log: ${LOG_DIR}/processing_${SLURM_JOB_ID}.log"
echo "[$(date)] Job finished"
echo "=========================================="
