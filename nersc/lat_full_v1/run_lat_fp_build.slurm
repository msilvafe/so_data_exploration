#!/bin/bash
# TEMPLATE: confirm the account, QOS and environment found in phase 1 before using it, and ASK before sbatch.
#SBATCH --job-name=lat-fp-build
#SBATCH --account=TODO
#SBATCH --qos=TODO
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.log
# Per LAT tube: detector-hours, loaded days and cut-step counts per detector for the focal-plane map page.
# Scale: on tiger 75,493 groups took 4 min on 32 CPUs (job 5274714, 5.8 GB max RSS).
# TODO: load the SO environment found in phase 1 (the same one used for the stats DB)
cd "$HOME/so_data_exploration/tiger/202601_v4/lat_stats"
python3 lat_fp_build.py --config "$HOME/so_data_exploration/nersc/lat_full_v1/lat_fp_full_v1.yaml" --nproc 64
