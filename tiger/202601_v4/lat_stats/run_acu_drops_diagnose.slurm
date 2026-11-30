#!/bin/bash -l

#SBATCH --account=simonsobs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:30:00
#SBATCH --job-name=LAT-acu-drops
#SBATCH --mail-user maximiliano.silva-feaver@yale.edu
#SBATCH --mail-type all

set -e

# Log file
log="/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/lat_20261114/analysis/acu_drops/log_acu_drops_${SLURM_JOB_ID}"

#=========== Compute runtime parameters ============

echo "Using ${NODES} node(s), which have ${NODE_SLOTS} thread slots each."
echo "Starting ${NODE_PROC} process(es) per node (${NPROC} total), each with ${PROC_THREADS} OpenMP threads."

export OMP_NUM_THREADS=2

launch_str="srun --cpus-per-task=2 --export=ALL "

#=========== Run it ============

PWG_SCRIPTS_PATH=/home/ms3067/so_data_exploration/tiger/202601_v4/lat_stats

com="${launch_str} python3 ${PWG_SCRIPTS_PATH}/acu_drops_diagnose.py \
/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/lat_20261114/analysis/acu_drops \
obs_1760046759_lati1_111 \
obs_1764066997_lati4_111 \
obs_1764068827_latc1_111 \
obs_1764068815_lati4_111 \
obs_1764627216_lati1_111 \
obs_1764657216_lati1_111"

echo ${com}
echo "Launching pipeline at $(date)"
eval ${com} >> ${log} 2>&1

echo "Ending batch script at $(date)"
