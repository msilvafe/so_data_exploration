#!/bin/bash
#SBATCH --job-name=sat-qr-fp
#SBATCH --account=simonsobs
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly/%x_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu

# One-off: build only the focal-plane detector-hours (longterm/<platform>/fp_dethours.npz) and render the reports
# into a test folder to look at the new focal-plane maps before the weekly job publishes them.
cd /home/ms3067/so_data_exploration/tiger/202601_v4
for p in satp1 satp2 satp3; do
    srun --mpi=pmix_v3 --ntasks=1 --cpus-per-task=4 --mem=48G --exact python3 sat_quality_reports.py build --only fp --platforms ${p} > /scratch/gpfs/SIMONSOBS/sat-iso/v4/weekly/qr_fp_build_${p}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
python3 sat_quality_reports.py render --weekly-start 2026-09-27 --monthly-start 2026-08-01 --output-root /scratch/gpfs/SIMONSOBS/users/ms3067/tmp/qr_fp_test
