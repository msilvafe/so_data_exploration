#!/bin/bash
#SBATCH --job-name=sat-qr-build
#SBATCH --account=simonsobs
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly/%x_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu

cd /home/ms3067/so_data_exploration/tiger/202601_v4
for p in satp1 satp2 satp3; do
    # the wiki script imports MPI; a bare python3 inside a job aborts at MPI_Init without a PMI launch
    srun --mpi=pmix_v3 --ntasks=1 --cpus-per-task=4 --mem=75G --exact python3 sat_quality_reports.py build --platforms ${p} > /scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly/qr_build_${p}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
python3 sat_quality_reports.py render --weekly-start 2026-09-27 --monthly-start 2026-08-01
