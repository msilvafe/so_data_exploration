#!/bin/bash
#SBATCH --job-name=iso_v4_satp1
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --time=01:05:00
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --account=simonsobs
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu

# Run iso-v4 processing for SATPv1 using sotodlib get_exec_env (MPI/process-pool)
# Full observatory preprocessing for all SATp1 observations with batched database commits

# Force the soconda env's python3 (with sotodlib/yaml/etc.) first on PATH.
# Needed because --export=ALL forwards whatever PATH the submitting shell had,
# which can be polluted by an unrelated project virtualenv shadowing python3.
export PATH="/scratch/gpfs/SIMONSOBS/env/v0.6.18/soconda_v0.6.18/bin:${PATH}"

# Use the working copy of sotodlib at ~/repos/sotodlib -- the same one the real
# preprocessing runs from -- rather than the copy installed in the soconda env.
# The env copy is older: its preprocess AzSS.select() references a nonexistent
# self.azss_stats_name, so every proc-stage pipeline raises AttributeError and
# no noise statistics are collected.
export PYTHONPATH="/home/ms3067/repos/sotodlib${PYTHONPATH:+:${PYTHONPATH}}"

# Set OpenMP threads to match cpus-per-task to prevent oversubscription
export OMP_NUM_THREADS=1

# Configuration
BASE_DIR="${HOME}/repos/iso-sat/v4_paper"
SCRIPT_PATH="/home/ms3067/so_data_exploration/track_cuts_and_stats_parallel.py"
SAT_TAG="satp1"

# Config and observation list paths
INIT_CONFIG="${BASE_DIR}/preprocessing/satp1/preprocessing_config_20260802_init.yaml"
PROC_CONFIG="${BASE_DIR}/preprocessing/satp1/preprocessing_config_20260802_proc_t2pcut.yaml"
OBS_LIST="${BASE_DIR}/preprocessing/satp1/listv4_paper.txt"

# Derive version number from the proc config name. Strip the prefix and the
# .yaml suffix, then drop the "_proc" token wherever it sits, so that a plain
# and a variant config both give a sensible tag:
#   preprocessing_config_20260417_proc.yaml        -> satp1_20260417
#   preprocessing_config_20260802_proc_t2pcut.yaml -> satp1_20260802_t2pcut
# (Stripping a literal "_proc.yaml" suffix does NOT match a variant name and
# would leave ".yaml" embedded in the output directory.)
PROC_BASENAME="$(basename "${PROC_CONFIG}")"
DATE_TAG="${PROC_BASENAME#preprocessing_config_}"
DATE_TAG="${DATE_TAG%.yaml}"
DATE_TAG="${DATE_TAG/_proc/}"
VERSION_NUMBER="${SAT_TAG}_${DATE_TAG}"

OUTPUT_BASE="/scratch/gpfs/SIMONSOBS/sat-iso/v4/cuts_stats/${VERSION_NUMBER}"
DB_DIR="${OUTPUT_BASE}/databases"
AGG_DIR="${OUTPUT_BASE}/aggregation"
LOG_DIR="${OUTPUT_BASE}/logs"
DB_PATH="${DB_DIR}/iso_v4_${VERSION_NUMBER}.sqlite"

# Create output directories
mkdir -p "${DB_DIR}" "${AGG_DIR}" "${LOG_DIR}"

if ! cd "${BASE_DIR}"; then
    echo "[$(date)] Failed to cd to base directory: ${BASE_DIR}"
    exit 1
fi

echo "=========================================="
echo "ISO-V4 Processing for SATPv1"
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
