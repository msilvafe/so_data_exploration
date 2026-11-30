#!/bin/bash -l

#SBATCH --account=simonsobs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=03:00:00
#SBATCH --job-name=LAT-i4ws0-psd
#SBATCH --mail-user maximiliano.silva-feaver@yale.edu
#SBATCH --mail-type all

set -e

export SOTODLIB_RESOURCES='{"de421.bsp": "file:///scratch/gpfs/SIMONSOBS/planets/de421.bsp"}'

# Log file
log="/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/lat_20261114/analysis/i4ws0/log_i4ws0_psd_${SLURM_JOB_ID}"

#=========== Compute runtime parameters ============

echo "Using ${NODES} node(s), which have ${NODE_SLOTS} thread slots each."
echo "Starting ${NODE_PROC} process(es) per node (${NPROC} total), each with ${PROC_THREADS} OpenMP threads."

export OMP_NUM_THREADS=4

launch_str="srun --cpus-per-task=32 --export=ALL "

#=========== Run it ============

PWG_SCRIPTS_PATH=/home/ms3067/so_data_exploration/tiger/202601_v4/lat_stats

com="${launch_str} python3 ${PWG_SCRIPTS_PATH}/i4ws0_psd.py \
/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/lat_20261114/analysis/i4ws0 \
--nproc 8"

echo ${com}
echo "Launching pipeline at $(date)"
eval ${com} >> ${log} 2>&1

echo "Ending batch script at $(date)"
