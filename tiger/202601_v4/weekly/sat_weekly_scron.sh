#!/bin/bash -l
# Sunday driver for the weekly SAT update (installed with scrontab; see sat_weekly.scrontab).
# The soconda module sets the python, PYTHONUSERBASE and SLURM_MPI_TYPE=pmix_v3 that the
# submitted jobs inherit; a scrontab job starts without the interactive shell's modules.
module use --append /scratch/gpfs/SIMONSOBS/modules
module load soconda
python3 /home/ms3067/so_data_exploration/tiger/202601_v4/weekly/sat_weekly_update.py submit "$@"
