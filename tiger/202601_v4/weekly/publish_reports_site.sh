#!/bin/bash
# Publish the SAT data-quality reports to the site public_html, optionally after an agent review.
# Run it yourself on a tiger LOGIN node: it uses your `site_login` ssh host (password + TOTP) and asks
# before submitting any job or copying anything.
#
#   publish_reports_site.sh             ask, then rsync the reports
#   publish_reports_site.sh --review    Claude reviews the newest week first (private), you approve
#                                        any proposed jobs one by one, then ask about the rsync
#   publish_reports_site.sh --review --dry-run   show the prompt and the claude command only
#
# Destination: site_login:/so/home/msilvafe/public_html/sat_quality_reports/
# Reports only go to the site now, not to NERSC.
set -euo pipefail
exec /scratch/gpfs/SIMONSOBS/env/v0.6.24/soconda_v0.6.24/bin/python3 \
    /home/ms3067/so_data_exploration/tiger/202601_v4/weekly/sat_weekly_review.py "$@"
