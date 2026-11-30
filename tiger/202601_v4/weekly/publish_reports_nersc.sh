#!/bin/bash
# Publish the SAT data-quality reports to the NERSC science portal, optionally after an agent review.
# Run it yourself on a tiger LOGIN node: it uses your `nersc` ssh host (password + Duo) and asks
# before submitting any job or copying anything.
#
#   publish_reports_nersc.sh             ask, then rsync the reports
#   publish_reports_nersc.sh --review    Claude reviews the newest week first (private), you approve
#                                        any proposed jobs one by one, then ask about the rsync
#   publish_reports_nersc.sh --review --dry-run   show the prompt and the claude command only
#
# Public URL: https://portal.nersc.gov/project/sobs/users/msilvafe/sat_quality_reports/
# The portal has no password protection (NERSC notes): check the content can be public.
set -euo pipefail
exec /scratch/gpfs/SIMONSOBS/env/v0.6.24/soconda_v0.6.24/bin/python3 \
    /home/ms3067/so_data_exploration/tiger/202601_v4/weekly/sat_weekly_review.py "$@"
