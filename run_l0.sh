#!/usr/bin/env bash
# L0 experiments: collapse check, VICReg vs LeJEPA (SIGReg), lambda sweep, longer SIGReg run.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python

run() { echo "=== $*"; $PY tiny_lejepa.py "$@"; }

run --tag none      --reg none   --steps 600  --log-every 100 --workers 2
run --tag vicreg    --reg vicreg --steps 600  --log-every 100 --workers 2
run --tag sigreg600 --reg sigreg --lamb 0.02  --steps 600 --log-every 100 --workers 2
run --tag lamb_low  --reg sigreg --lamb 0.001 --steps 600 --log-every 100 --workers 2
run --tag lamb_high --reg sigreg --lamb 0.2   --steps 600 --log-every 100 --workers 2
run --tag sigreg    --reg sigreg --lamb 0.02  --steps 3000 --log-every 100 --workers 2
echo "=== ALL DONE"
