#!/bin/bash
#SBATCH --job-name=iso_v4_satp1_statsupdate
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --account=simonsobs
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu

# Run iso-v4 processing for SATp3 using sotodlib get_exec_env (MPI/process-pool)
# Full observatory preprocessing for all SATp3 observations with batched database commits

# Set OpenMP threads to match cpus-per-task to prevent oversubscription
export OMP_NUM_THREADS=1

# Configuration
BASE_DIR="${HOME}/repos/iso-sat/v4"
LOCAL_DIR="${HOME}/iso-sat-local/v4"   # personal _update configs and 261102 contexts (not in the iso-sat repo)
SCRIPT_PATH="/home/ms3067/so_data_exploration/track_cuts_and_stats_parallel.py"
SAT_TAG="satp1"

# Config and observation list paths. The _update configs are the ones that point
# at the live satp3_20260702_{init,proc}_temp archives (the non-_temp dirs are an
# older partial run) and at the 261102 context, which is the only one with
# metadata past 2026-01-08.
INIT_CONFIG="${LOCAL_DIR}/preprocessing/satp1/preprocessing_config_260702_init_update.yaml"
PROC_CONFIG="${LOCAL_DIR}/preprocessing/satp1/preprocessing_config_260702_proc_update.yaml"
# The 23 observations recovered by the 20261109 metarecover run (56 groups),
# now merged into satp1_20260702_{init,proc}. Their placeholder rows already
# exist in the stats db with no data, so --overwrite is required: the default
# path filters on obs_id already being present and would skip all of them.
OBS_LIST="/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/merge/list_statsupdate_satp1.txt"

# Derive version number from proc config name, e.g. preprocessing_config_20260417_proc.yaml -> satp3_20260417
PROC_BASENAME="$(basename "${PROC_CONFIG}")"
DATE_TAG="${PROC_BASENAME#preprocessing_config_}"
DATE_TAG="${DATE_TAG%.yaml}"
DATE_TAG="${DATE_TAG%_update}"
DATE_TAG="${DATE_TAG%_proc}"
VERSION_NUMBER="${SAT_TAG}_${DATE_TAG}"

OUTPUT_BASE="/scratch/gpfs/SIMONSOBS/sat-iso/v4/cuts_stats/${VERSION_NUMBER}"
DB_DIR="${OUTPUT_BASE}/databases"
# AGGREGATION IS REDIRECTED TO SCRATCH, DELIBERATELY.
# The satp2/satp3 statsupdate runs wrote --aggregate-output into the production
# aggregation/ directory, which REPLACED the full-survey raw
# noise_aggregation_<band>.h5 files with just the recovered observations
# (450MB -> 3.6MB). Those raw files are not recoverable without a full rerun.
# Writing here keeps the production files untouched while still producing the
# per-detector noise the _cmb append needs:
#   append_cmb.py <this dir>/noise_aggregation_<band>.h5 \
#                 <production>/noise_aggregation_<band>_cmb.h5
AGG_DIR="/scratch/gpfs/SIMONSOBS/users/ms3067/tmp/merge/satp1_recovery_agg"
LOG_DIR="${OUTPUT_BASE}/logs"
DB_PATH="${DB_DIR}/iso_v4_${VERSION_NUMBER}.sqlite"

# Create output directories
mkdir -p "${DB_DIR}" "${AGG_DIR}" "${LOG_DIR}"

if ! cd "${BASE_DIR}"; then
    echo "[$(date)] Failed to cd to base directory: ${BASE_DIR}"
    exit 1
fi

echo "=========================================="
echo "ISO-V4 Processing for SATp3"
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
    --proc-config "${PROC_CONFIG}" \
    --obs-list "${OBS_LIST}" \
    --db-path "${DB_PATH}" \
    --batch-size 100 \
    --verbosity 1 \
    --overwrite \
    --nprocs ${SLURM_NTASKS} \
    --aggregate-noise Q \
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
echo "ISO-V4 Processing Complete"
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
