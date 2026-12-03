#!/bin/bash
#SBATCH --job-name=lat_20261130_cuts_stats
#SBATCH --account=mp107b
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=2
#SBATCH --time=07:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu
#SBATCH --output=/global/cfs/cdirs/sobs/users/msilvafe/shared_files/quack_data/lat_20261130/cuts_and_stats/logs/%x_%j.log

# Cuts-and-stats DB + per-detector T noise aggregation for the LAT full/v1
# preprocessing archive (M. McCrackan, /global/cfs/cdirs/sobs/lat-iso/full/v1).
# Single-layer archive: no proc config. Wafer slots from obsdb (3 per tube);
# the LF tube o6 is archived as one group per band with wafer_slot 'ws.'.
#
# Chunked: the obs list is split into NCHUNKS pieces, each run as its own srun
# with its own DB and aggregation files. Job 62337123 (one srun over everything)
# died after 1 h on a Slingshot error on rank 0 ("cxil_map: write error", then
# MPI_Mrecv failures) and lost the in-memory aggregation; this way a failure
# costs one chunk. A chunk is finished when chunks/NN/done exists; a resubmit
# skips finished chunks and redoes the rest from scratch. merge_chunks.py
# combines them once all are done.
#
# Overridable from the environment (used for the validation run under salloc):
#   OBS_LIST, OUTPUT_BASE, NTASKS, NCHUNKS
set -uo pipefail
module load soconda/20260812_0.2.5
export OMP_NUM_THREADS=1
export TMPDIR=/global/cfs/cdirs/sobs/users/msilvafe/tmp/lat_20261130
# Mitigations for the rank-0 receive failure: plain probe+recv instead of matched
# probes in mpi4py, and hybrid (hardware then software) message matching on the NIC.
export MPI4PY_RC_RECV_MPROBE=0
export FI_CXI_RX_MATCH_MODE=hybrid
# Print Slingshot network counters if there are network timeouts (docs.nersc.gov/performance/network).
export MPICH_OFI_CXI_COUNTER_REPORT=2

REPO=/global/u1/m/msilvafe/repos/so_data_exploration
VERSION=lat_20261130
INIT_CONFIG=/global/cfs/cdirs/sobs/lat-iso/full/v1/preprocessing/configs/lat_cfg_261119.yaml
OUTPUT_BASE=${OUTPUT_BASE:-/global/cfs/cdirs/sobs/users/msilvafe/shared_files/quack_data/${VERSION}/cuts_and_stats}
OBS_LIST=${OBS_LIST:-/global/cfs/cdirs/sobs/users/msilvafe/shared_files/quack_data/${VERSION}/obslist_${VERSION}.txt}
NTASKS=${NTASKS:-${SLURM_NTASKS}}
NCHUNKS=${NCHUNKS:-10}
DB_DIR=${OUTPUT_BASE}/databases; AGG_DIR=${OUTPUT_BASE}/aggregation; LOG_DIR=${OUTPUT_BASE}/logs
CHUNK_DIR=${OUTPUT_BASE}/chunks
mkdir -p "${DB_DIR}" "${AGG_DIR}" "${LOG_DIR}" "${CHUNK_DIR}" "${TMPDIR}"

echo "[$(date -u)] ${VERSION} cuts and stats: job ${SLURM_JOB_ID:-none}, ${SLURM_NNODES:-?} nodes, ${NTASKS} tasks, ${NCHUNKS} chunks"
echo "sotodlib: $(python -c 'import sotodlib; print(sotodlib.__version__, sotodlib.__file__)')  repo: $(git -C ${REPO} rev-parse --short HEAD) $(git -C ${REPO} status --porcelain | wc -l) uncommitted"
echo "config ${INIT_CONFIG}"; echo "obs list ${OBS_LIST} ($(wc -l < ${OBS_LIST}) obs)"

# Split the obs list once (round-robin, so every chunk spans the full date range);
# later resubmits reuse the same split.
if [ ! -f "${CHUNK_DIR}/00/obslist.txt" ]; then
  for i in $(seq 0 $((NCHUNKS-1))); do mkdir -p "${CHUNK_DIR}/$(printf %02d $i)"; done
  awk -v n=${NCHUNKS} -v d="${CHUNK_DIR}" 'NF{printf "%s\n", $0 > sprintf("%s/%02d/obslist.txt", d, (NR-1)%n)}' "${OBS_LIST}"
fi

cd "${REPO}"
nfail=0
for i in $(seq 0 $((NCHUNKS-1))); do
  C=${CHUNK_DIR}/$(printf %02d $i)
  if [ -f "${C}/done" ]; then echo "chunk ${i}: already done"; continue; fi
  rm -f "${C}"/cuts_stats.sqlite* "${C}"/noise_aggregation_*.h5     # partial output of an earlier attempt
  echo "[$(date -u)] chunk ${i}: $(wc -l < ${C}/obslist.txt) obs"
  srun -n ${NTASKS} --cpus-per-task=${SLURM_CPUS_PER_TASK:-2} --cpu-bind=cores --export=ALL \
    python3 "${REPO}/track_cuts_and_stats_parallel.py" \
      --init-config "${INIT_CONFIG}" \
      --obs-list "${C}/obslist.txt" \
      --db-path "${C}/cuts_stats.sqlite" \
      --wafers-from-obsdb \
      --wafer-override "o6=ws." \
      --batch-size 100 \
      --verbosity 1 \
      --nprocs ${NTASKS} \
      --aggregate-noise T \
      --aggregate-output "${C}/noise_aggregation" \
      > "${LOG_DIR}/processing_${SLURM_JOB_ID:-local}_chunk$(printf %02d $i).log" 2>&1
  status=$?
  if [ ${status} -eq 0 ] && grep -q "Final results" "${LOG_DIR}/processing_${SLURM_JOB_ID:-local}_chunk$(printf %02d $i).log"; then
    touch "${C}/done"
    echo "[$(date -u)] chunk ${i}: done, $(sqlite3 ${C}/cuts_stats.sqlite 'select count(*) from obs') rows"
  else
    nfail=$((nfail+1)); echo "[$(date -u)] chunk ${i}: FAILED (exit ${status})"
  fi
done

if [ ${nfail} -eq 0 ]; then
  srun -n 1 -N 1 python3 "${REPO}/nersc/lat_full_v1/merge_chunks.py" "${OUTPUT_BASE}" "${VERSION}" ${NCHUNKS}
  status=$?
else
  echo "${nfail} chunk(s) failed; resubmit to redo them"; status=1
fi
echo "[$(date -u)] exit ${status}"; ls -lh "${DB_DIR}" "${AGG_DIR}" 2>/dev/null
exit ${status}
