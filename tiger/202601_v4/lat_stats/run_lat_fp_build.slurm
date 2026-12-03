#!/bin/bash
#SBATCH --job-name=lat-fp-build
#SBATCH --account=simonsobs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gpfs/SIMONSOBS/users/ms3067/quack_data/cuts_and_stats/lat_20261114/analysis/fp_maps/%x_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maximiliano.silva-feaver@yale.edu
# Per LAT tube: detector-hours, loaded days and cut-step counts per detector (lat_20261114 archive) for the
# focal-plane map page (lat_fp_site.py).
cd /home/ms3067/so_data_exploration/tiger/202601_v4/lat_stats
/scratch/gpfs/SIMONSOBS/env/v0.6.24/soconda_v0.6.24/bin/python3 lat_fp_build.py --nproc 32
