#!/usr/bin/env bash
# Switch gaitedge to the full wide field of view at 50 fps.
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
CONF=/etc/gaitedge/edge.yaml
systemctl stop gaitedge
# copy the updated code into the installed tree (same as install_pi.sh's code step)
rsync -a --delete --exclude venv --exclude data --exclude 'app/samples' \
  --exclude '.git' --exclude '__pycache__' /home/admin/Desktop/gait/ /opt/gaitedge/src-tree/
cp -n "$CONF" "$CONF.bak-$(date +%Y%m%d-%H%M%S)" || true
sed -i 's/^\(  fps:\s*\)60\b/\150/' "$CONF"
grep -q '^  sensor_mode:' "$CONF" || sed -i 's/^\(  rotate:.*\)$/\1\n  sensor_mode: full           # whole wide lens; max ~56 fps/' "$CONF"
sed -i 's/^\(  sensor_mode:\s*\)auto/\1full/' "$CONF"
echo "== camera section now:"; sed -n '/^camera:/,/^$/p' "$CONF"
cd /tmp && sudo -u gaitedge /opt/gaitedge/venv/bin/python -m gaitedge --config "$CONF" doctor 2>&1 | grep -E '^\[(ok |FAIL)' || true
systemctl start gaitedge
sleep 6
journalctl -u gaitedge -n 40 --no-pager | grep -E "Selected sensor format|camera picamera2|Error|error" || true
systemctl is-active gaitedge
